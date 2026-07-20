#!/usr/bin/env python3
"""Closed-world compiler for JSMB DataMaster loader proposals.

The planner is allowed to select only enum values.  It cannot provide Python,
paths, data, parameters, or prose.  This module validates that small typed
proposal and deterministically splices one reviewed training-only recipe into
the exact released ``MyDataLoader.setup`` implementation.  Invalid provider
output is represented by an explicit, content-addressed abstention; it is never
repaired or retried here.

This compiler deliberately does not replace DataMaster's red/black tree, UCT
policy, or physical execution.  It is a narrow code-authority boundary for the
released loader-write step.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = 1
# The receipt shape remains v1.  The semantic grammar/schema identities are
# v2 because this revision adds one reviewed, executable red-node adapter; it
# is not evidence-compatible with the earlier abstention-only red grammar.
COMPILER_GRAMMAR_ID = "jsmb-datamaster-loader-allowlist-v2"
PROPOSAL_SCHEMA_ID = "jsmb-datamaster-loader-proposal-v2"
SPOOKY_APPROVED_SOURCE_VARIANT = "spooky.approved_text_author_pool.v1"
SOURCE_USAGE_MARKER_PRODUCER = "jsmb_compiled_spooky_source_adapter_v1"
SOURCE_USAGE_MARKER_DIRECTORY = "jsmb_source_usage"

JSMB_TASKS = (
    "aerial-cactus-identification",
    "denoising-dirty-documents",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "nomad2018-predict-transparent-conductors",
    "spooky-author-identification",
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
)
STAGES = ("red", "black")
SLOTS = (0, 1)
EXPECTED_GAIN_BANDS = ("negative", "neutral", "small", "medium")
EXPECTED_COST_BANDS = ("negligible", "low", "medium")
RISK_CODES = (
    "none",
    "coverage_loss",
    "composition_shift",
    "augmentation_shift",
)
PROVIDER_FAILURE_CODES = (
    "http_error",
    "transport_error",
    "not_json",
    "wrong_shape",
    "wrong_tool",
    "invalid_arguments",
    "schema_invalid",
    "truncated",
)

_BASE_DATALOADER_RELATIVE = Path(
    "playground/search_dataset_tools/operate_submission/base_dataloader.py"
)
_LOADER_RELATIVE = Path("initial_code/data_loader_format")
_HELPER_NAME = "_jsmb_apply_compiled_recipe"
_NOOP_VARIANT = "black.noop_abstention.v1"
_RED_VARIANTS = {
    0: "red.no_approved_source_abstention.v1",
    1: "red.no_compatible_adapter_abstention.v1",
}

_APPROVED_DESCRIPTION_FIELDS = {
    "approval_sha256",
    "candidate_id",
    "content_sha256",
    "license",
    "materialized_path_sha256",
    "overlap_audit_passed",
    "producer_identity",
    "seed_sha256",
    "task_id",
}


class LoaderCompilerError(ValueError):
    """The closed compiler contract was violated."""


def canonical_json(value: Any) -> str:
    """Serialize evidence deterministically and reject non-finite numbers."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def approved_source_availability(workspace: str | Path, task_id: str) -> int:
    """Return a bounded, content-free count from the trusted released Data Pool.

    This is used only to tell the typed planner whether its one reviewed source
    action can possibly do work.  Paths and descriptions never leave this
    local verifier, and the count grants no additional compiler authority.
    """

    if task_id != "spooky-author-identification":
        return 0
    root = Path(workspace).resolve()
    path = root / "memory_tree" / "data_link.json"
    if not path.exists():
        return 0
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_048_576:
        raise LoaderCompilerError("released data-link authority is invalid")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LoaderCompilerError("released data-link authority is malformed") from exc
    if not isinstance(payload, Mapping) or len(payload) > 2:
        raise LoaderCompilerError("released data-link authority exceeds its closed shape")
    count = 0
    for name in sorted(payload):
        entry = payload[name]
        if (
            type(name) is not str
            or not isinstance(entry, Mapping)
            or set(entry) != {"dataset_id", "path", "init_description", "comment"}
            or type(entry["dataset_id"]) is not int
            or entry["dataset_id"] <= 0
            or type(entry["path"]) is not str
            or type(entry["init_description"]) is not str
            or not isinstance(entry["comment"], list)
        ):
            raise LoaderCompilerError("released data-link entry shape is invalid")
        try:
            description = json.loads(entry["init_description"])
        except json.JSONDecodeError as exc:
            raise LoaderCompilerError("released approval description is malformed") from exc
        if not isinstance(description, Mapping) or set(description) != _APPROVED_DESCRIPTION_FIELDS:
            raise LoaderCompilerError("released approval description shape is invalid")
        hex_fields = (
            "approval_sha256",
            "content_sha256",
            "materialized_path_sha256",
            "seed_sha256",
        )
        if any(
            type(description[field]) is not str
            or re.fullmatch(r"[0-9a-f]{64}", str(description[field])) is None
            for field in hex_fields
        ):
            raise LoaderCompilerError("released approval hash is invalid")
        source = Path(entry["path"])
        if (
            description["producer_identity"] != "datamaster_compatible_catalog_seed"
            or description["task_id"] != task_id
            or description["overlap_audit_passed"] is not True
            or type(description["license"]) is not str
            or re.fullmatch(r"source_[0-9a-f]{64}", str(description["candidate_id"])) is None
            or not source.is_absolute()
            or source.is_symlink()
            or not source.exists()
            or sha256_json({"absolute_materialization_path": str(source.resolve())})
            != description["materialized_path_sha256"]
        ):
            raise LoaderCompilerError("released approval identity/binding is invalid")
        count += 1
    return count


@dataclass(frozen=True)
class ProposalContext:
    task_id: str
    stage: str
    slot: int
    agent_seed: int = 0

    def validate(self) -> None:
        if self.task_id not in JSMB_TASKS:
            raise LoaderCompilerError("task is outside locked JSMB-8")
        if self.stage not in STAGES:
            raise LoaderCompilerError("stage must be red or black")
        if self.slot not in SLOTS:
            raise LoaderCompilerError("slot must be zero or one")
        if type(self.agent_seed) is not int or self.agent_seed not in {0, 1, 2}:
            raise LoaderCompilerError("agent seed is outside the frozen frame")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "agent_seed": self.agent_seed,
            "slot": self.slot,
            "stage": self.stage,
            "task_id": self.task_id,
        }


@dataclass(frozen=True)
class TypedProposal:
    variant_id: str
    expected_gain_band: str
    expected_cost_band: str
    risk_code: str

    def as_dict(self) -> dict[str, str]:
        return {
            "expected_cost_band": self.expected_cost_band,
            "expected_gain_band": self.expected_gain_band,
            "risk_code": self.risk_code,
            "variant_id": self.variant_id,
        }


@dataclass(frozen=True)
class VariantDescriptor:
    variant_id: str
    outcome: str
    mutation_scope: str
    immutable_validation: bool
    immutable_test: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "immutable_test": self.immutable_test,
            "immutable_validation": self.immutable_validation,
            "mutation_scope": self.mutation_scope,
            "outcome": self.outcome,
            "variant_id": self.variant_id,
        }


@dataclass(frozen=True)
class CompiledLoader:
    source: str
    receipt: Mapping[str, Any]

    @property
    def source_sha256(self) -> str:
        return str(self.receipt["compiled_loader_sha256"])

    @property
    def assembly_sha256(self) -> str:
        return str(self.receipt["assembly_sha256"])

    def verify(self) -> None:
        if sha256_text(self.source) != self.source_sha256:
            raise LoaderCompilerError("compiled loader content hash mismatch")
        verify_receipt(self.receipt)


# Each black slot offers one reviewed task-specific action and an explicit
# abstention.  The only executable red action is the finite Spooky adapter
# below.  It can consume only entries already admitted into released
# DataMaster memory by the separate provenance/licence/overlap gate.
_ACTION_IDS: Mapping[str, Mapping[int, str]] = {
    "aerial-cactus-identification": {
        0: "aerial.training_id_deduplicate.v1",
        1: "aerial.mild_training_color_jitter.v1",
    },
    "denoising-dirty-documents": {
        0: "denoising.training_pair_deduplicate.v1",
        1: "denoising.paired_training_hflip.v1",
    },
    "jigsaw-toxic-comment-classification-challenge": {
        0: "jigsaw.training_text_label_deduplicate.v1",
        1: "jigsaw.rare_label_training_rebalance.v1",
    },
    "leaf-classification": {
        0: "leaf.training_feature_label_deduplicate.v1",
        1: "leaf.deterministic_class_rebalance.v1",
    },
    "nomad2018-predict-transparent-conductors": {
        0: "nomad.training_row_target_deduplicate.v1",
        1: "nomad.target_quantile_training_rebalance.v1",
    },
    "spooky-author-identification": {
        0: "spooky.training_text_label_deduplicate.v1",
        1: "spooky.deterministic_class_rebalance.v1",
    },
    "text-normalization-challenge-english-language": {
        0: "english.training_mapping_deduplicate.v1",
        1: "english.training_mapping_laplace.v1",
    },
    "text-normalization-challenge-russian-language": {
        0: "russian.training_aligned_deduplicate.v1",
        1: "russian.deterministic_target_rebalance.v1",
    },
}


def variant_catalog(context: ProposalContext) -> tuple[VariantDescriptor, ...]:
    """Return the complete finite catalog for exactly one task/tree slot."""

    context.validate()
    if context.stage == "red":
        if context.task_id == "spooky-author-identification" and context.slot == 0:
            return (
                VariantDescriptor(
                    variant_id=SPOOKY_APPROVED_SOURCE_VARIANT,
                    outcome="applied",
                    mutation_scope="training_only",
                    immutable_validation=True,
                    immutable_test=True,
                ),
                VariantDescriptor(
                    variant_id=_RED_VARIANTS[context.slot],
                    outcome="model_abstention",
                    mutation_scope="none",
                    immutable_validation=True,
                    immutable_test=True,
                ),
            )
        return (
            VariantDescriptor(
                variant_id=_RED_VARIANTS[context.slot],
                outcome="model_abstention",
                mutation_scope="none",
                immutable_validation=True,
                immutable_test=True,
            ),
        )
    return (
        VariantDescriptor(
            variant_id=_ACTION_IDS[context.task_id][context.slot],
            outcome="applied",
            mutation_scope="training_only",
            immutable_validation=True,
            immutable_test=True,
        ),
        VariantDescriptor(
            variant_id=_NOOP_VARIANT,
            outcome="model_abstention",
            mutation_scope="none",
            immutable_validation=True,
            immutable_test=True,
        ),
    )


def proposal_schema(context: ProposalContext) -> dict[str, Any]:
    """Build the provider schema; every planner-owned leaf is an enum."""

    variants = [item.variant_id for item in variant_catalog(context)]
    return {
        "$id": PROPOSAL_SCHEMA_ID,
        "additionalProperties": False,
        "properties": {
            "proposal": {
                "additionalProperties": False,
                "properties": {
                    "expected_cost_band": {
                        "enum": list(EXPECTED_COST_BANDS),
                        "type": "string",
                    },
                    "expected_gain_band": {
                        "enum": list(EXPECTED_GAIN_BANDS),
                        "type": "string",
                    },
                    "risk_code": {"enum": list(RISK_CODES), "type": "string"},
                    "variant_id": {"enum": variants, "type": "string"},
                },
                "required": [
                    "variant_id",
                    "expected_gain_band",
                    "expected_cost_band",
                    "risk_code",
                ],
                "type": "object",
            }
        },
        "required": ["proposal"],
        "type": "object",
    }


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise LoaderCompilerError(f"{label} has missing or additional fields")


def validate_proposal(payload: Any, context: ProposalContext) -> TypedProposal:
    """Validate without coercion, defaults, repair, or unknown-field removal."""

    context.validate()
    if not isinstance(payload, Mapping):
        raise LoaderCompilerError("provider payload is not an object")
    _exact_keys(payload, {"proposal"}, "provider payload")
    proposal = payload["proposal"]
    if not isinstance(proposal, Mapping):
        raise LoaderCompilerError("proposal is not an object")
    fields = {
        "variant_id",
        "expected_gain_band",
        "expected_cost_band",
        "risk_code",
    }
    _exact_keys(proposal, fields, "proposal")
    if any(type(proposal[name]) is not str for name in fields):
        raise LoaderCompilerError("proposal fields must be strings")
    variants = {item.variant_id for item in variant_catalog(context)}
    if proposal["variant_id"] not in variants:
        raise LoaderCompilerError("variant is outside the task/stage/slot catalog")
    if proposal["expected_gain_band"] not in EXPECTED_GAIN_BANDS:
        raise LoaderCompilerError("expected gain band is invalid")
    if proposal["expected_cost_band"] not in EXPECTED_COST_BANDS:
        raise LoaderCompilerError("expected cost band is invalid")
    if proposal["risk_code"] not in RISK_CODES:
        raise LoaderCompilerError("risk code is invalid")
    return TypedProposal(
        variant_id=str(proposal["variant_id"]),
        expected_gain_band=str(proposal["expected_gain_band"]),
        expected_cost_band=str(proposal["expected_cost_band"]),
        risk_code=str(proposal["risk_code"]),
    )


def _aerial_deduplicate() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    frame = loader.train_data["train_df"]
    keep = ~frame["id"].astype(str).duplicated(keep="first")
    cleaned = frame.loc[keep].reset_index(drop=True)
    loader.train_data["train_df"] = cleaned
    loader.train_data["train_loader"].dataset.df = cleaned
'''


def _aerial_color_jitter() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    dataset = loader.train_data["train_loader"].dataset
    current = dataset.transform
    if not isinstance(current, transforms.Compose):
        raise TypeError("released aerial training transform contract drifted")
    dataset.transform = transforms.Compose([
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08),
        *list(current.transforms),
    ])
'''


def _denoising_deduplicate() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    seen = set()
    cleaned = []
    for dirty, clean, image_id in loader.train_data:
        key = str(image_id)
        if key not in seen:
            seen.add(key)
            cleaned.append((dirty, clean, image_id))
    loader.train_data = cleaned
'''


def _denoising_hflip() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    original = list(loader.train_data)
    augmented = [
        (np.fliplr(dirty).copy(), np.fliplr(clean).copy(), str(image_id) + "__jsmb_hflip")
        for dirty, clean, image_id in original
    ]
    loader.train_data = original + augmented
'''


def _jigsaw_deduplicate() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    import unicodedata
    frame = loader.train_data["train_df"]
    validation_mask = frame["fold"].to_numpy() == 0
    training = frame.loc[~validation_mask].copy()
    normalized = training["comment_text"].fillna("").astype(str).map(
        lambda value: " ".join(unicodedata.normalize("NFKC", value).split())
    )
    signature = normalized
    for label in loader.train_data["label_cols"]:
        signature = signature + "\x1f" + training[label].astype(str)
    keep = ~signature.duplicated(keep="first")
    training = training.loc[keep].copy()
    training.loc[:, "comment_text"] = normalized.loc[keep]
    validation = frame.loc[validation_mask]
    loader.train_data["train_df"] = pd.concat([training, validation]).sort_index()
'''


def _jigsaw_rebalance() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    frame = loader.train_data["train_df"]
    validation_mask = frame["fold"].to_numpy() == 0
    training = frame.loc[~validation_mask]
    labels = list(loader.train_data["label_cols"])
    if len(training) == 0:
        return
    matrix = training[labels].to_numpy(dtype=float)
    frequency = np.maximum(matrix.sum(axis=0), 1.0)
    rarity = (matrix / frequency).sum(axis=1)
    take = max(1, min(len(training), len(training) // 4))
    order = np.argsort(-rarity, kind="mergesort")[:take]
    duplicated = training.iloc[order].copy()
    duplicated.loc[:, "id"] = [
        str(value) + "__jsmb_rare_" + str(index)
        for index, value in enumerate(duplicated["id"].astype(str))
    ]
    loader.train_data["train_df"] = pd.concat([frame, duplicated], ignore_index=True)
'''


def _leaf_deduplicate() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    inputs = np.asarray(loader.train_data["X_train"])
    targets = np.asarray(loader.train_data["y_train"])
    seen = set()
    keep = []
    for index, (row, target) in enumerate(zip(inputs, targets)):
        key = (np.ascontiguousarray(row).tobytes(), int(target))
        if key not in seen:
            seen.add(key)
            keep.append(index)
    loader.train_data["X_train"] = inputs[np.asarray(keep, dtype=int)]
    loader.train_data["y_train"] = targets[np.asarray(keep, dtype=int)]
'''


def _leaf_rebalance() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    inputs = np.asarray(loader.train_data["X_train"])
    targets = np.asarray(loader.train_data["y_train"])
    classes, counts = np.unique(targets, return_counts=True)
    if len(classes) == 0:
        return
    target_count = int(counts.max())
    selected = []
    for label in classes:
        indices = np.flatnonzero(targets == label)
        selected.extend(indices[np.arange(target_count) % len(indices)].tolist())
    selected = np.asarray(selected, dtype=int)
    loader.train_data["X_train"] = inputs[selected]
    loader.train_data["y_train"] = targets[selected]
    loader.train_data["class_weights"] = np.ones(len(classes), dtype=float)
'''


def _nomad_rebuild_full() -> str:
    return r'''
    loader.train_data["X_full"] = pd.concat([
        loader.train_data["X_train"], loader.train_data["X_val"]
    ], ignore_index=True)
    loader.train_data["y1_full"] = pd.concat([
        loader.train_data["y1_train"], loader.train_data["y1_val"]
    ], ignore_index=True)
    loader.train_data["y2_full"] = pd.concat([
        loader.train_data["y2_train"], loader.train_data["y2_val"]
    ], ignore_index=True)
'''


def _nomad_deduplicate() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    inputs = loader.train_data["X_train"].reset_index(drop=True)
    first = loader.train_data["y1_train"].reset_index(drop=True)
    second = loader.train_data["y2_train"].reset_index(drop=True)
    joined = pd.concat([inputs, first.rename("__jsmb_y1"), second.rename("__jsmb_y2")], axis=1)
    keep = ~joined.duplicated(keep="first")
    loader.train_data["X_train"] = inputs.loc[keep].reset_index(drop=True)
    loader.train_data["y1_train"] = first.loc[keep].reset_index(drop=True)
    loader.train_data["y2_train"] = second.loc[keep].reset_index(drop=True)
''' + _nomad_rebuild_full()


def _nomad_rebalance() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    inputs = loader.train_data["X_train"].reset_index(drop=True)
    first = loader.train_data["y1_train"].reset_index(drop=True)
    second = loader.train_data["y2_train"].reset_index(drop=True)
    combined = (first.rank(pct=True, method="first") + second.rank(pct=True, method="first")) / 2.0
    bins = np.minimum((combined.to_numpy() * 4).astype(int), 3)
    present, counts = np.unique(bins, return_counts=True)
    if len(present) == 0:
        return
    target_count = int(counts.max())
    selected = []
    for bucket in present:
        indices = np.flatnonzero(bins == bucket)
        selected.extend(indices[np.arange(target_count) % len(indices)].tolist())
    selected = np.asarray(selected, dtype=int)
    loader.train_data["X_train"] = inputs.iloc[selected].reset_index(drop=True)
    loader.train_data["y1_train"] = first.iloc[selected].reset_index(drop=True)
    loader.train_data["y2_train"] = second.iloc[selected].reset_index(drop=True)
''' + _nomad_rebuild_full()


def _spooky_deduplicate() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    import unicodedata
    inputs = np.asarray(loader.train_data["X_train"], dtype=object)
    targets = np.asarray(loader.train_data["y_train"])
    normalized = np.asarray([
        " ".join(unicodedata.normalize("NFKC", str(value)).split()) for value in inputs
    ], dtype=object)
    seen = set()
    keep = []
    for index, (text, target) in enumerate(zip(normalized, targets)):
        key = (text, int(target))
        if key not in seen:
            seen.add(key)
            keep.append(index)
    keep = np.asarray(keep, dtype=int)
    loader.train_data["X_train"] = normalized[keep]
    loader.train_data["y_train"] = targets[keep]
'''


def _spooky_rebalance() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    inputs = np.asarray(loader.train_data["X_train"])
    targets = np.asarray(loader.train_data["y_train"])
    classes, counts = np.unique(targets, return_counts=True)
    if len(classes) == 0:
        return
    target_count = int(counts.max())
    selected = []
    for label in classes:
        indices = np.flatnonzero(targets == label)
        selected.extend(indices[np.arange(target_count) % len(indices)].tolist())
    selected = np.asarray(selected, dtype=int)
    loader.train_data["X_train"] = inputs[selected]
    loader.train_data["y_train"] = targets[selected]
'''


def _spooky_approved_source() -> str:
    """Return the reviewed, finite adapter for one admitted Spooky CSV.

    The generated loader has no provider-selected path or code.  At execution
    time it reads only the released workspace's ``memory_tree/data_link.json``
    authority record, verifies every identity/hash binding, and writes a
    content-free, self-addressed marker for the selected node.
    """

    return r'''
def _jsmb_apply_compiled_recipe(loader):
    import hashlib
    import json
    import os
    import re
    import unicodedata
    from pathlib import Path

    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

    def digest_bytes(value):
        return hashlib.sha256(value).hexdigest()

    def digest_file(path):
        result = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1048576), b""):
                result.update(chunk)
        return result.hexdigest()

    def materialization(path):
        if path.is_symlink() or not path.exists():
            raise RuntimeError("approved source path is missing or a symlink")
        if path.is_file():
            return digest_file(path), path.stat().st_size, [path] if path.suffix.casefold() == ".csv" else []
        if not path.is_dir():
            raise RuntimeError("approved source is not a regular file or directory")
        records = []
        csvs = []
        total = 0
        for current, directories, files in os.walk(path, followlinks=False):
            base = Path(current)
            for name in sorted(list(directories) + list(files)):
                if (base / name).is_symlink():
                    raise RuntimeError("approved source tree contains a symlink")
            for name in sorted(files):
                entry = base / name
                if not entry.is_file():
                    raise RuntimeError("approved source tree contains a non-file")
                size = entry.stat().st_size
                total += size
                records.append({"path": entry.relative_to(path).as_posix(), "bytes": size, "sha256": digest_file(entry)})
                if entry.suffix.casefold() == ".csv":
                    csvs.append(entry)
        if not records:
            raise RuntimeError("approved source tree is empty")
        return digest_bytes(canonical(records).encode("utf-8")), total, sorted(csvs, key=lambda item: item.relative_to(path).as_posix())

    workspace = Path.cwd().resolve()
    runtime_entry = Path(__file__)
    if runtime_entry.is_symlink():
        raise RuntimeError("released runtime is outside its workspace")
    runtime = runtime_entry.resolve()
    if runtime.parent != workspace:
        raise RuntimeError("released runtime is outside its workspace")
    match = re.fullmatch(r"code_([A-Za-z0-9_-]{4,128})", runtime.stem)
    if match is None:
        raise RuntimeError("released runtime node binding is invalid")
    node_id = match.group(1)
    selected_loader = workspace / ("code_" + node_id + "_dataloader.py")
    if selected_loader.is_symlink() or not selected_loader.is_file():
        raise RuntimeError("selected dataloader binding is missing")
    loader_sha256 = digest_file(selected_loader)
    data_link_path = workspace / "memory_tree" / "data_link.json"
    if data_link_path.exists():
        if data_link_path.is_symlink() or not data_link_path.is_file() or data_link_path.stat().st_size > 1048576:
            raise RuntimeError("released data_link authority is invalid")
        data_link_bytes = data_link_path.read_bytes()
        try:
            data_link = json.loads(data_link_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("released data_link authority is malformed") from exc
        data_link_sha256 = digest_bytes(data_link_bytes)
    else:
        data_link = {}
        data_link_sha256 = None
    if not isinstance(data_link, dict) or len(data_link) > 2:
        raise RuntimeError("released data_link authority exceeds its closed shape")

    expected_description = {"approval_sha256", "candidate_id", "content_sha256", "license", "materialized_path_sha256", "overlap_audit_passed", "producer_identity", "seed_sha256", "task_id"}
    approved = []
    for name in sorted(data_link):
        entry = data_link[name]
        if not isinstance(name, str) or not isinstance(entry, dict) or set(entry) != {"dataset_id", "path", "init_description", "comment"}:
            raise RuntimeError("released data_link entry shape is invalid")
        if type(entry["dataset_id"]) is not int or entry["dataset_id"] <= 0 or not isinstance(entry["comment"], list):
            raise RuntimeError("released data_link entry identity is invalid")
        if not isinstance(entry["path"], str) or not isinstance(entry["init_description"], str):
            raise RuntimeError("released data_link entry binding is invalid")
        try:
            description = json.loads(entry["init_description"])
        except json.JSONDecodeError as exc:
            raise RuntimeError("released data_link approval description is malformed") from exc
        if not isinstance(description, dict) or set(description) != expected_description:
            raise RuntimeError("released data_link approval description shape is invalid")
        hex_fields = ("approval_sha256", "content_sha256", "materialized_path_sha256", "seed_sha256")
        if any(not isinstance(description[field], str) or re.fullmatch(r"[0-9a-f]{64}", description[field]) is None for field in hex_fields):
            raise RuntimeError("released data_link approval hash is invalid")
        if (
            description["producer_identity"] != "datamaster_compatible_catalog_seed"
            or description["task_id"] != "spooky-author-identification"
            or description["overlap_audit_passed"] is not True
            or not isinstance(description["license"], str)
            or re.fullmatch(r"source_[0-9a-f]{64}", str(description["candidate_id"])) is None
        ):
            raise RuntimeError("released data_link entry is not an approved Spooky source")
        source = Path(entry["path"])
        if not source.is_absolute() or digest_bytes(canonical({"absolute_materialization_path": str(source.resolve())}).encode("utf-8")) != description["materialized_path_sha256"]:
            raise RuntimeError("released data_link path binding changed")
        content_sha256, source_bytes, csvs = materialization(source)
        if content_sha256 != description["content_sha256"] or source_bytes > 100000000:
            raise RuntimeError("approved source content binding changed")
        approved.append((description, source, csvs))

    existing_x = np.asarray(loader.train_data["X_train"], dtype=object)
    existing_y = np.asarray(loader.train_data["y_train"])
    if len(existing_x) != len(existing_y) or getattr(loader, "label_encoder", None) is None:
        raise RuntimeError("released Spooky training contract drifted")
    known_authors = {str(value) for value in loader.label_encoder.classes_}
    seen_texts = {" ".join(unicodedata.normalize("NFKC", str(value)).split()) for value in existing_x}
    rows_added = 0
    selected = None
    selected_csv = None
    additions_x = []
    additions_y = []
    for description, source, csvs in approved:
        for csv_path in csvs:
            if csv_path.is_symlink() or not csv_path.is_file() or csv_path.stat().st_size > 100000000:
                raise RuntimeError("approved CSV binding is invalid")
            try:
                frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
                if len(frame.columns) == 2 and set(map(str, frame.columns)) == {"text", "author"}:
                    frame = frame.loc[:, ["text", "author"]]
                else:
                    frame = pd.read_csv(csv_path, header=None, dtype=str, keep_default_na=False)
                    if len(frame.columns) != 2:
                        continue
                    frame.columns = ["text", "author"]
            except (OSError, UnicodeDecodeError, ValueError, pd.errors.ParserError):
                continue
            if len(frame) > 1000000:
                raise RuntimeError("approved CSV row ceiling exceeded")
            candidate_x = []
            candidate_y = []
            local_seen = set(seen_texts)
            for text, author in frame[["text", "author"]].itertuples(index=False, name=None):
                normalized = " ".join(unicodedata.normalize("NFKC", str(text)).split())
                label = str(author).strip()
                if not normalized or len(normalized) > 100000 or label not in known_authors or normalized in local_seen:
                    continue
                local_seen.add(normalized)
                candidate_x.append(normalized)
                candidate_y.append(int(loader.label_encoder.transform([label])[0]))
            if candidate_x:
                additions_x = candidate_x
                additions_y = candidate_y
                selected = (description, source)
                selected_csv = csv_path
                seen_texts = local_seen
                break
        if selected is not None:
            break
    if selected is not None and selected_csv is not None:
        loader.train_data["X_train"] = np.concatenate([existing_x, np.asarray(additions_x, dtype=object)])
        loader.train_data["y_train"] = np.concatenate([existing_y, np.asarray(additions_y, dtype=existing_y.dtype)])
        rows_added = len(additions_x)

    description = selected[0] if selected is not None else (approved[0][0] if approved else None)
    source = selected[1] if selected is not None else (approved[0][1] if approved else None)
    marker = {
        "schema_version": 1,
        "producer_identity": "jsmb_compiled_spooky_source_adapter_v1",
        "variant_id": "spooky.approved_text_author_pool.v1",
        "task_id": "spooky-author-identification",
        "node_id": node_id,
        "selected_loader_sha256": loader_sha256,
        "data_link_sha256": data_link_sha256,
        "status": "applied" if rows_added > 0 else ("incompatible" if approved else "no_source"),
        "rows_added": rows_added,
        "candidate_id": None if description is None else description["candidate_id"],
        "approval_sha256": None if description is None else description["approval_sha256"],
        "source_content_sha256": None if description is None else description["content_sha256"],
        "source_path_sha256": None if description is None else description["materialized_path_sha256"],
        "source_csv_sha256": None if selected_csv is None else digest_file(selected_csv),
        "source_csv_path_sha256": None if selected_csv is None else digest_bytes(canonical({"absolute_source_csv_path": str(selected_csv.resolve())}).encode("utf-8")),
        "seed_sha256": None if description is None else description["seed_sha256"],
        "validation_mutated": False,
        "holdout_mutated": False,
        "test_mutated": False,
        "private_labels_present": False,
    }
    marker["marker_sha256"] = digest_bytes(canonical(marker).encode("utf-8"))
    marker_bytes = (canonical(marker) + "\n").encode("utf-8")
    marker_root = workspace / "jsmb_source_usage"
    if marker_root.exists() and (marker_root.is_symlink() or not marker_root.is_dir()):
        raise RuntimeError("usage marker directory binding is invalid")
    marker_root.mkdir(mode=0o700, exist_ok=True)
    marker_path = marker_root / (node_id + ".json")
    if marker_path.exists():
        if marker_path.is_symlink() or marker_path.read_bytes() != marker_bytes:
            raise RuntimeError("immutable usage marker changed")
    else:
        temporary = marker_root / ("." + node_id + "." + str(os.getpid()) + ".tmp")
        with temporary.open("xb") as handle:
            handle.write(marker_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, marker_path)
'''


def _english_deduplicate() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    for table_name in ("mem_counts", "left_counts", "right_counts", "tri_counts"):
        table = loader.train_data[table_name]
        for context in sorted(table, key=repr):
            counts = table[context]
            for target in sorted(counts, key=repr):
                counts[target] = 1 if counts[target] > 0 else 0
'''


def _english_laplace() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
    for table_name in ("mem_counts", "left_counts", "right_counts", "tri_counts"):
        table = loader.train_data[table_name]
        for context in sorted(table, key=repr):
            counts = table[context]
            for target in sorted(counts, key=repr):
                counts[target] = int(counts[target]) + 1
'''


def _russian_validation_ids() -> str:
    return r'''
    sentence_ids = np.asarray(loader.train_data["sentence_ids"])
    configured = loader.train_data["val_sentence_ids"]
    if configured is None:
        return
    validation_ids = set(configured)
    training_mask = np.asarray([value not in validation_ids for value in sentence_ids], dtype=bool)
'''


def _russian_deduplicate() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
''' + _russian_validation_ids() + r'''
    aligned = ("X_word", "X_suffix", "X_prefix", "X_case", "X_uidx", "y_norm", "y_class", "sentence_ids")
    seen = set()
    keep = []
    for index in range(len(sentence_ids)):
        if not training_mask[index]:
            keep.append(index)
            continue
        key = tuple(
            np.ascontiguousarray(np.asarray(loader.train_data[name])[index]).tobytes()
            for name in aligned[:-1]
        )
        if key not in seen:
            seen.add(key)
            keep.append(index)
    keep = np.asarray(keep, dtype=int)
    for name in aligned:
        loader.train_data[name] = np.asarray(loader.train_data[name])[keep]
'''


def _russian_rebalance() -> str:
    return r'''
def _jsmb_apply_compiled_recipe(loader):
''' + _russian_validation_ids() + r'''
    aligned = ("X_word", "X_suffix", "X_prefix", "X_case", "X_uidx", "y_norm", "y_class", "sentence_ids")
    targets = np.asarray(loader.train_data["y_norm"])
    training_indices = np.flatnonzero(training_mask)
    if len(training_indices) == 0:
        return
    classes, counts = np.unique(targets[training_indices], return_counts=True)
    target_count = int(counts.max())
    selected = np.flatnonzero(~training_mask).tolist()
    for label in classes:
        indices = training_indices[targets[training_indices] == label]
        selected.extend(indices[np.arange(target_count) % len(indices)].tolist())
    selected = np.asarray(sorted(selected), dtype=int)
    for name in aligned:
        loader.train_data[name] = np.asarray(loader.train_data[name])[selected]
'''


_HELPER_FACTORIES = {
    SPOOKY_APPROVED_SOURCE_VARIANT: _spooky_approved_source,
    "aerial.training_id_deduplicate.v1": _aerial_deduplicate,
    "aerial.mild_training_color_jitter.v1": _aerial_color_jitter,
    "denoising.training_pair_deduplicate.v1": _denoising_deduplicate,
    "denoising.paired_training_hflip.v1": _denoising_hflip,
    "jigsaw.training_text_label_deduplicate.v1": _jigsaw_deduplicate,
    "jigsaw.rare_label_training_rebalance.v1": _jigsaw_rebalance,
    "leaf.training_feature_label_deduplicate.v1": _leaf_deduplicate,
    "leaf.deterministic_class_rebalance.v1": _leaf_rebalance,
    "nomad.training_row_target_deduplicate.v1": _nomad_deduplicate,
    "nomad.target_quantile_training_rebalance.v1": _nomad_rebalance,
    "spooky.training_text_label_deduplicate.v1": _spooky_deduplicate,
    "spooky.deterministic_class_rebalance.v1": _spooky_rebalance,
    "english.training_mapping_deduplicate.v1": _english_deduplicate,
    "english.training_mapping_laplace.v1": _english_laplace,
    "russian.training_aligned_deduplicate.v1": _russian_deduplicate,
    "russian.deterministic_target_rebalance.v1": _russian_rebalance,
}


def _read_regular_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise LoaderCompilerError("pinned source must be a regular non-symlink file")
    return path.read_text(encoding="utf-8")


def _loader_contract(source: str) -> tuple[ast.Module, ast.ClassDef, ast.FunctionDef]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise LoaderCompilerError("loader is not valid Python") from exc
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MyDataLoader"
    ]
    if len(classes) != 1:
        raise LoaderCompilerError("loader must define exactly one top-level MyDataLoader")
    loader_class = classes[0]
    if len(loader_class.bases) != 1 or not isinstance(loader_class.bases[0], ast.Name):
        raise LoaderCompilerError("MyDataLoader must have one direct base")
    if loader_class.bases[0].id != "BaseDataLoader":
        raise LoaderCompilerError("MyDataLoader must directly extend BaseDataLoader")
    setup = [
        node
        for node in loader_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "setup"
    ]
    async_setup = [
        node
        for node in loader_class.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "setup"
    ]
    if len(setup) != 1 or async_setup:
        raise LoaderCompilerError("MyDataLoader must define one synchronous setup")
    return tree, loader_class, setup[0]


def _assignment_path(target: ast.AST) -> tuple[str, ...]:
    if isinstance(target, ast.Name):
        return (target.id,)
    if isinstance(target, ast.Attribute):
        return _assignment_path(target.value) + (target.attr,)
    if isinstance(target, ast.Subscript):
        path = _assignment_path(target.value)
        value = target.slice
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return path + (value.value,)
        return path + ("<dynamic>",)
    return ()


def _validate_helper(helper: str) -> None:
    try:
        tree = ast.parse(helper)
    except SyntaxError as exc:
        raise LoaderCompilerError("reviewed helper is not valid Python") from exc
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == _HELPER_NAME
    ]
    if len(functions) != 1 or len(tree.body) != 1:
        raise LoaderCompilerError("reviewed helper must contain exactly one function")
    if any(
        isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.Global, ast.Nonlocal))
        for node in ast.walk(tree)
    ):
        raise LoaderCompilerError("reviewed helper contains a forbidden construct")
    immutable_names = {
        "test_data",
        "X_test",
        "test_ids",
        "X_val",
        "y_val",
        "X_holdout",
        "y_holdout",
        "val_df",
        "val_loader",
    }
    for node in ast.walk(functions[0]):
        targets: list[ast.AST] = []
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if isinstance(node, ast.Assign):
                targets.extend(node.targets)
            else:
                targets.append(node.target)
        for target in targets:
            if immutable_names.intersection(_assignment_path(target)):
                raise LoaderCompilerError("helper mutates test or validation state")


def _inject_recipe(loader_source: str, helper: str) -> str:
    _, _, setup = _loader_contract(loader_source)
    _validate_helper(helper)
    if setup.end_lineno is None:
        raise LoaderCompilerError("Python did not expose setup source bounds")
    lines = loader_source.splitlines(keepends=True)
    call = f"        {_HELPER_NAME}(self)\n"
    lines.insert(setup.end_lineno, call)
    compiled = "".join(lines).rstrip() + "\n\n" + helper.strip() + "\n"
    tree, _, compiled_setup = _loader_contract(compiled)
    calls = [
        node
        for node in ast.walk(compiled_setup)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == _HELPER_NAME
    ]
    if len(calls) != 1:
        raise LoaderCompilerError("compiled setup must invoke one reviewed recipe")
    helpers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == _HELPER_NAME
    ]
    if len(helpers) != 1:
        raise LoaderCompilerError("compiled module must define one reviewed recipe")
    return compiled


def _validate_assembly(
    base_dataloader_source: str,
    loader_source: str,
    algorithm_source: str | None,
) -> tuple[str, str]:
    pieces = [base_dataloader_source.rstrip(), loader_source.rstrip()]
    if algorithm_source is not None:
        if "from __future__" in algorithm_source:
            raise LoaderCompilerError("assembled algorithm may not contain future imports")
        pieces.append(algorithm_source.rstrip())
    assembly = "\n\n".join(pieces) + "\n"
    try:
        tree = ast.parse(assembly)
        compile(tree, "<jsmb-datamaster-assembly>", "exec")
    except (SyntaxError, ValueError, TypeError) as exc:
        raise LoaderCompilerError("assembled loader and algorithm are invalid") from exc
    base_classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BaseDataLoader"
    ]
    loader_classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MyDataLoader"
    ]
    if len(base_classes) != 1 or len(loader_classes) != 1:
        raise LoaderCompilerError("assembly must contain one base and one task loader")
    return assembly, sha256_text(assembly)


def _receipt(
    *,
    context: ProposalContext,
    schema: Mapping[str, Any],
    proposal: TypedProposal | None,
    planner_status: str,
    provider_failure_code: str | None,
    variant_id: str,
    base_loader_source: str,
    compiled_loader_source: str,
    base_dataloader_source: str,
    algorithm_source: str | None,
    assembly_sha256: str,
    helper_sha256: str | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "algorithm_sha256": (
            None if algorithm_source is None else sha256_text(algorithm_source)
        ),
        "assembly_sha256": assembly_sha256,
        "base_dataloader_sha256": sha256_text(base_dataloader_source),
        "base_loader_sha256": sha256_text(base_loader_source),
        "compiled_loader_sha256": sha256_text(compiled_loader_source),
        "compiler_grammar_id": COMPILER_GRAMMAR_ID,
        "context": context.as_dict(),
        "helper_sha256": helper_sha256,
        "immutable_test_semantics": True,
        "immutable_validation_semantics": True,
        "mutation_scope": "training_only" if planner_status == "applied" else "none",
        "planner_status": planner_status,
        "proposal_schema_id": PROPOSAL_SCHEMA_ID,
        "proposal_schema_sha256": sha256_json(schema),
        "proposal_codes": None if proposal is None else proposal.as_dict(),
        "proposal_sha256": None if proposal is None else sha256_json(proposal.as_dict()),
        "provider_code_accepted": False,
        "provider_failure_code": provider_failure_code,
        "provider_rows_or_outcomes_forwarded": False,
        "schema_version": SCHEMA_VERSION,
        "variant_id": variant_id,
    }
    body["receipt_sha256"] = sha256_json(body)
    return body


def verify_receipt(receipt: Mapping[str, Any]) -> None:
    """Verify the self-addressed receipt without trusting unknown fields."""

    expected = receipt.get("receipt_sha256")
    if type(expected) is not str or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise LoaderCompilerError("receipt content address is invalid")
    body = dict(receipt)
    del body["receipt_sha256"]
    if sha256_json(body) != expected:
        raise LoaderCompilerError("receipt content address mismatch")


def _pinned_sources(
    reference_dir: str | Path,
    context: ProposalContext,
    expected_base_loader_sha256: str | None,
) -> tuple[str, str]:
    root = Path(reference_dir).resolve()
    loader_path = root / _LOADER_RELATIVE / context.task_id / "data_loader.py"
    base_path = root / _BASE_DATALOADER_RELATIVE
    loader_source = _read_regular_file(loader_path)
    base_source = _read_regular_file(base_path)
    _loader_contract(loader_source)
    if expected_base_loader_sha256 is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_base_loader_sha256):
            raise LoaderCompilerError("expected loader hash is invalid")
        if sha256_text(loader_source) != expected_base_loader_sha256:
            raise LoaderCompilerError("pinned loader source hash drifted")
    return loader_source, base_source


def compile_loader(
    *,
    reference_dir: str | Path,
    context: ProposalContext,
    payload: Any,
    algorithm_source: str | None = None,
    expected_base_loader_sha256: str | None = None,
) -> CompiledLoader:
    """Validate a typed proposal and deterministically compile its loader."""

    proposal = validate_proposal(payload, context)
    schema = proposal_schema(context)
    base_loader, base_dataloader = _pinned_sources(
        reference_dir, context, expected_base_loader_sha256
    )
    selected = {
        item.variant_id: item for item in variant_catalog(context)
    }[proposal.variant_id]
    helper: str | None = None
    if selected.outcome == "applied":
        try:
            helper = _HELPER_FACTORIES[proposal.variant_id]().strip() + "\n"
        except KeyError as exc:
            raise LoaderCompilerError("catalog action lacks a reviewed helper") from exc
        compiled_source = _inject_recipe(base_loader, helper)
    else:
        compiled_source = base_loader
    _, assembly_hash = _validate_assembly(
        base_dataloader, compiled_source, algorithm_source
    )
    receipt = _receipt(
        context=context,
        schema=schema,
        proposal=proposal,
        planner_status=selected.outcome,
        provider_failure_code=None,
        variant_id=proposal.variant_id,
        base_loader_source=base_loader,
        compiled_loader_source=compiled_source,
        base_dataloader_source=base_dataloader,
        algorithm_source=algorithm_source,
        assembly_sha256=assembly_hash,
        helper_sha256=None if helper is None else sha256_text(helper),
    )
    result = CompiledLoader(source=compiled_source, receipt=receipt)
    result.verify()
    return result


def compile_provider_failure_abstention(
    *,
    reference_dir: str | Path,
    context: ProposalContext,
    provider_failure_code: str,
    algorithm_source: str | None = None,
    expected_base_loader_sha256: str | None = None,
) -> CompiledLoader:
    """Compile the fail-closed no-op used after the sole provider attempt fails."""

    context.validate()
    if provider_failure_code not in PROVIDER_FAILURE_CODES:
        raise LoaderCompilerError("provider failure code is outside the closed enum")
    schema = proposal_schema(context)
    base_loader, base_dataloader = _pinned_sources(
        reference_dir, context, expected_base_loader_sha256
    )
    _, assembly_hash = _validate_assembly(
        base_dataloader, base_loader, algorithm_source
    )
    receipt = _receipt(
        context=context,
        schema=schema,
        proposal=None,
        planner_status="generation_failure_abstention",
        provider_failure_code=provider_failure_code,
        variant_id="generation_failure_abstention",
        base_loader_source=base_loader,
        compiled_loader_source=base_loader,
        base_dataloader_source=base_dataloader,
        algorithm_source=algorithm_source,
        assembly_sha256=assembly_hash,
        helper_sha256=None,
    )
    result = CompiledLoader(source=base_loader, receipt=receipt)
    result.verify()
    return result


def reviewed_helper_source(variant_id: str) -> str:
    """Expose reviewed source for audit/tests; unknown IDs remain fail-closed."""

    try:
        helper = _HELPER_FACTORIES[variant_id]().strip() + "\n"
    except KeyError as exc:
        raise LoaderCompilerError("variant has no reviewed helper") from exc
    _validate_helper(helper)
    return helper
