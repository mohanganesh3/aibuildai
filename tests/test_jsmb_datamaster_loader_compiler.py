from __future__ import annotations

import ast
import copy
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.jsmb_aopen import TaskContext, compile_candidate, run_mock_planning
from src.jsmb_datamaster_loader_compiler import (
    EXPECTED_COST_BANDS,
    EXPECTED_GAIN_BANDS,
    JSMB_TASKS,
    PROVIDER_FAILURE_CODES,
    RISK_CODES,
    CompiledLoader,
    LoaderCompilerError,
    ProposalContext,
    SOURCE_USAGE_MARKER_DIRECTORY,
    SOURCE_USAGE_MARKER_PRODUCER,
    SPOOKY_APPROVED_SOURCE_VARIANT,
    compile_loader,
    compile_provider_failure_abstention,
    proposal_schema,
    reviewed_helper_source,
    sha256_json,
    sha256_text,
    validate_proposal,
    variant_catalog,
    verify_receipt,
)
from src.jsmb_datamaster_template import render_datamaster_algorithm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ROOT = PROJECT_ROOT / "references" / "DataMaster"
PROBE_ALGORITHM = "def jsmb_algorithm_probe():\n    return MyDataLoader\n"

_AOPEN_TASKS = {
    "aerial-cactus-identification": ("image_feature_classification", "classification", "roc_auc", "maximize", ["id", "has_cactus"], "anchor"),
    "denoising-dirty-documents": ("image_denoising", "regression", "rmse", "minimize", ["id", "value"], "anchor"),
    "jigsaw-toxic-comment-classification-challenge": ("text_classification", "classification", "mean_columnwise_roc_auc", "maximize", ["id", "toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"], "anchor"),
    "leaf-classification": ("tabular", "classification", "multiclass_log_loss", "minimize", ["id", "class_a", "class_b", "class_c"], "anchor"),
    "nomad2018-predict-transparent-conductors": ("tabular", "regression", "mean_columnwise_rmsle", "minimize", ["id", "formation_energy_ev_natom", "bandgap_energy_ev"], "anchor"),
    "spooky-author-identification": ("text_classification", "classification", "multiclass_log_loss", "minimize", ["id", "EAP", "HPL", "MWS"], "anchor"),
    "text-normalization-challenge-english-language": ("token_normalization", "sequence", "token_accuracy", "maximize", ["id", "after"], "c2"),
    "text-normalization-challenge-russian-language": ("token_normalization", "sequence", "token_accuracy", "maximize", ["id", "after"], "c2"),
}


def _payload(variant_id: str) -> dict[str, object]:
    return {
        "proposal": {
            "variant_id": variant_id,
            "expected_gain_band": "small",
            "expected_cost_band": "low",
            "risk_code": "none",
        }
    }


def _all_contexts() -> list[ProposalContext]:
    return [
        ProposalContext(task_id=task, stage=stage, slot=slot, agent_seed=seed)
        for task in JSMB_TASKS
        for stage in ("red", "black")
        for slot in (0, 1)
        for seed in (0,)
    ]


def _all_context_variants() -> list[tuple[ProposalContext, str]]:
    return [
        (context, variant.variant_id)
        for context in _all_contexts()
        for variant in variant_catalog(context)
    ]


def _planner_leaf_schemas(schema: dict[str, object]) -> list[dict[str, object]]:
    proposal = schema["properties"]["proposal"]  # type: ignore[index]
    properties = proposal["properties"]  # type: ignore[index]
    return list(properties.values())  # type: ignore[union-attr]


@pytest.mark.parametrize("context", _all_contexts())
def test_proposal_schema_is_exact_and_enum_only(context: ProposalContext) -> None:
    schema = proposal_schema(context)
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["proposal"]
    proposal = schema["properties"]["proposal"]
    assert proposal["additionalProperties"] is False
    assert set(proposal["required"]) == {
        "variant_id",
        "expected_gain_band",
        "expected_cost_band",
        "risk_code",
    }
    for leaf in _planner_leaf_schemas(schema):
        assert leaf["type"] == "string"
        assert isinstance(leaf["enum"], list)
        assert leaf["enum"]
        assert set(leaf) == {"enum", "type"}


@pytest.mark.parametrize(("context", "variant_id"), _all_context_variants())
def test_exhaustive_catalog_compilation_is_byte_deterministic(
    context: ProposalContext,
    variant_id: str,
) -> None:
    first = compile_loader(
        reference_dir=REFERENCE_ROOT,
        context=context,
        payload=_payload(variant_id),
        algorithm_source=PROBE_ALGORITHM,
    )
    second = compile_loader(
        reference_dir=REFERENCE_ROOT,
        context=context,
        payload=_payload(variant_id),
        algorithm_source=PROBE_ALGORITHM,
    )
    assert first == second
    first.verify()
    assert first.receipt == second.receipt
    assert first.source == second.source
    assert first.source_sha256 == sha256_text(first.source)
    assert first.receipt["provider_code_accepted"] is False
    assert first.receipt["provider_rows_or_outcomes_forwarded"] is False
    assert first.receipt["immutable_validation_semantics"] is True
    assert first.receipt["immutable_test_semantics"] is True
    assert ast.parse(first.source)

    tree = ast.parse(first.source)
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MyDataLoader"
    ]
    assert len(classes) == 1
    assert len(classes[0].bases) == 1
    assert isinstance(classes[0].bases[0], ast.Name)
    assert classes[0].bases[0].id == "BaseDataLoader"
    setup = [
        node
        for node in classes[0].body
        if isinstance(node, ast.FunctionDef) and node.name == "setup"
    ]
    assert len(setup) == 1

    descriptor = {
        item.variant_id: item for item in variant_catalog(context)
    }[variant_id]
    assert first.receipt["planner_status"] == descriptor.outcome
    assert first.receipt["mutation_scope"] == descriptor.mutation_scope
    if descriptor.outcome == "applied":
        assert first.source != _released_loader(context.task_id)
        assert first.source.count("_jsmb_apply_compiled_recipe(self)") == 1
    else:
        assert first.source == _released_loader(context.task_id)


def _released_loader(task_id: str) -> str:
    return (
        REFERENCE_ROOT
        / "initial_code"
        / "data_loader_format"
        / task_id
        / "data_loader.py"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize("failure_code", PROVIDER_FAILURE_CODES)
def test_provider_failure_is_explicit_deterministic_noop(failure_code: str) -> None:
    context = ProposalContext(
        task_id="spooky-author-identification",
        stage="black",
        slot=0,
        agent_seed=1,
    )
    result = compile_provider_failure_abstention(
        reference_dir=REFERENCE_ROOT,
        context=context,
        provider_failure_code=failure_code,
        algorithm_source=PROBE_ALGORITHM,
    )
    again = compile_provider_failure_abstention(
        reference_dir=REFERENCE_ROOT,
        context=context,
        provider_failure_code=failure_code,
        algorithm_source=PROBE_ALGORITHM,
    )
    assert result == again
    assert result.source == _released_loader(context.task_id)
    assert result.receipt["planner_status"] == "generation_failure_abstention"
    assert result.receipt["provider_failure_code"] == failure_code
    assert result.receipt["proposal_sha256"] is None
    assert result.receipt["variant_id"] == "generation_failure_abstention"


def test_invalid_provider_output_is_not_repaired_or_coerced() -> None:
    context = ProposalContext(
        task_id="leaf-classification", stage="black", slot=0
    )
    valid_variant = variant_catalog(context)[0].variant_id
    invalid_payloads = [
        {"proposal": {"variant_id": valid_variant}},
        {**_payload(valid_variant), "code": "raise SystemExit"},
        {"proposal": {**_payload(valid_variant)["proposal"], "code": "pass"}},
        {"proposal": {**_payload(valid_variant)["proposal"], "risk_code": 0}},
        {"proposal": {**_payload(valid_variant)["proposal"], "variant_id": "unknown"}},
        ["not", "an", "object"],
    ]
    for payload in invalid_payloads:
        with pytest.raises(LoaderCompilerError):
            validate_proposal(payload, context)


def test_validation_enums_are_closed() -> None:
    context = ProposalContext(
        task_id="leaf-classification", stage="black", slot=1
    )
    variant = variant_catalog(context)[0].variant_id
    proposal = validate_proposal(_payload(variant), context)
    assert proposal.variant_id == variant
    assert proposal.expected_gain_band in EXPECTED_GAIN_BANDS
    assert proposal.expected_cost_band in EXPECTED_COST_BANDS
    assert proposal.risk_code in RISK_CODES


@pytest.mark.parametrize(
    "context",
    [
        ProposalContext("not-a-task", "black", 0),
        ProposalContext("leaf-classification", "blue", 0),
        ProposalContext("leaf-classification", "black", 2),
        ProposalContext("leaf-classification", "black", 0, 3),
    ],
)
def test_unknown_context_is_rejected(context: ProposalContext) -> None:
    with pytest.raises(LoaderCompilerError):
        proposal_schema(context)


def test_expected_released_loader_hash_detects_drift() -> None:
    context = ProposalContext(
        task_id="spooky-author-identification", stage="black", slot=0
    )
    with pytest.raises(LoaderCompilerError, match="hash drifted"):
        compile_loader(
            reference_dir=REFERENCE_ROOT,
            context=context,
            payload=_payload(variant_catalog(context)[0].variant_id),
            expected_base_loader_sha256="0" * 64,
        )


def test_receipt_is_content_addressed_and_tamper_evident() -> None:
    context = ProposalContext(
        task_id="spooky-author-identification", stage="black", slot=1
    )
    result = compile_loader(
        reference_dir=REFERENCE_ROOT,
        context=context,
        payload=_payload(variant_catalog(context)[0].variant_id),
    )
    verify_receipt(result.receipt)
    tampered = dict(result.receipt)
    tampered["planner_status"] = "model_abstention"
    with pytest.raises(LoaderCompilerError, match="content address mismatch"):
        verify_receipt(tampered)
    with pytest.raises(LoaderCompilerError, match="content hash mismatch"):
        CompiledLoader(source=result.source + "\n", receipt=result.receipt).verify()


def test_algorithm_future_import_cannot_break_static_assembly() -> None:
    context = ProposalContext(
        task_id="spooky-author-identification", stage="red", slot=0
    )
    with pytest.raises(LoaderCompilerError, match="future imports"):
        compile_loader(
            reference_dir=REFERENCE_ROOT,
            context=context,
            payload=_payload(variant_catalog(context)[0].variant_id),
            algorithm_source="from __future__ import annotations\n",
        )


@pytest.mark.parametrize("task_id", JSMB_TASKS)
def test_every_task_compiles_with_its_real_aopen_datamaster_wrapper(task_id: str) -> None:
    family, target, metric, direction, columns, candidate_id = _AOPEN_TASKS[task_id]
    task = TaskContext(task_id, family, target, metric, direction)
    candidate = compile_candidate(
        run_mock_planning(task, 0), candidate_id, tuning_rung=0
    )
    algorithm = render_datamaster_algorithm(
        task_id=task_id,
        agent_seed=0,
        compiled=candidate,
        submission_contract={"columns": columns},
        threads=1,
    )
    for slot in (0, 1):
        context = ProposalContext(task_id, "black", slot, 0)
        result = compile_loader(
            reference_dir=REFERENCE_ROOT,
            context=context,
            payload=_payload(variant_catalog(context)[0].variant_id),
            algorithm_source=algorithm.source,
        )
        assert result.receipt["algorithm_sha256"] == sha256_text(algorithm.source)
        result.verify()


class _Compose:
    def __init__(self, transforms: list[object]):
        self.transforms = transforms


class _ColorJitter:
    def __init__(self, **kwargs: float):
        self.kwargs = kwargs


class _Transforms:
    Compose = _Compose
    ColorJitter = _ColorJitter


def _run_helper(variant_id: str, loader: SimpleNamespace) -> None:
    namespace = {"np": np, "pd": pd, "transforms": _Transforms}
    exec(reviewed_helper_source(variant_id), namespace)
    namespace["_jsmb_apply_compiled_recipe"](loader)


def _snapshot_immutable(task_id: str, loader: SimpleNamespace) -> object:
    if task_id == "aerial-cactus-identification":
        return (
            loader.train_data["val_df"].copy(deep=True),
            copy.deepcopy(loader.test_data),
        )
    if task_id == "denoising-dirty-documents":
        return copy.deepcopy(loader.test_data)
    if task_id == "jigsaw-toxic-comment-classification-challenge":
        validation = loader.train_data["train_df"].query("fold == 0").copy(deep=True)
        return validation, copy.deepcopy(loader.test_data)
    if task_id == "leaf-classification":
        return (
            loader.train_data["X_val"].copy(),
            loader.train_data["y_val"].copy(),
            copy.deepcopy(loader.test_data),
        )
    if task_id == "nomad2018-predict-transparent-conductors":
        return (
            loader.train_data["X_val"].copy(deep=True),
            loader.train_data["y1_val"].copy(deep=True),
            loader.train_data["y2_val"].copy(deep=True),
            copy.deepcopy(loader.test_data),
        )
    if task_id == "spooky-author-identification":
        return (
            loader.train_data["X_val"].copy(),
            loader.train_data["y_val"].copy(),
            loader.train_data["X_holdout"].copy(),
            loader.train_data["y_holdout"].copy(),
            copy.deepcopy(loader.test_data),
        )
    if task_id == "text-normalization-challenge-english-language":
        return (
            loader.train_data["val_df"].copy(deep=True),
            loader.test_data.copy(deep=True),
        )
    if task_id == "text-normalization-challenge-russian-language":
        sentence_ids = loader.train_data["sentence_ids"]
        mask = np.isin(sentence_ids, list(loader.train_data["val_sentence_ids"]))
        aligned = ("X_word", "X_suffix", "X_prefix", "X_case", "X_uidx", "y_norm", "y_class")
        return (
            sentence_ids[mask].copy(),
            tuple(loader.train_data[name][mask].copy() for name in aligned),
            copy.deepcopy(loader.test_data),
        )
    raise AssertionError(task_id)


def _assert_immutable(task_id: str, loader: SimpleNamespace, before: object) -> None:
    after = _snapshot_immutable(task_id, loader)
    if task_id in {
        "aerial-cactus-identification",
        "jigsaw-toxic-comment-classification-challenge",
        "text-normalization-challenge-english-language",
    }:
        pd.testing.assert_frame_equal(before[0], after[0])
        if task_id == "text-normalization-challenge-english-language":
            pd.testing.assert_frame_equal(before[1], after[1])
        else:
            assert before[1] == after[1]
        return
    if task_id == "denoising-dirty-documents":
        assert len(before) == len(after)
        for left, right in zip(before, after):
            assert left[2] == right[2]
            np.testing.assert_array_equal(left[0], right[0])
            np.testing.assert_array_equal(left[1], right[1])
        return
    if task_id == "leaf-classification":
        np.testing.assert_array_equal(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        assert before[2] == after[2]
        return
    if task_id == "nomad2018-predict-transparent-conductors":
        pd.testing.assert_frame_equal(before[0], after[0])
        pd.testing.assert_series_equal(before[1], after[1])
        pd.testing.assert_series_equal(before[2], after[2])
        assert before[3] == after[3]
        return
    if task_id == "spooky-author-identification":
        for index in range(4):
            np.testing.assert_array_equal(before[index], after[index])
        assert before[4] == after[4]
        return
    if task_id == "text-normalization-challenge-russian-language":
        np.testing.assert_array_equal(before[0], after[0])
        for left, right in zip(before[1], after[1]):
            np.testing.assert_array_equal(left, right)
        assert before[2] == after[2]
        return
    raise AssertionError(task_id)


def _synthetic_loader(task_id: str) -> SimpleNamespace:
    if task_id == "aerial-cactus-identification":
        frame = pd.DataFrame({"id": ["a", "a", "b"], "has_cactus": [0, 0, 1]})
        dataset = SimpleNamespace(df=frame.copy(), transform=_Compose([object()]))
        return SimpleNamespace(
            train_data={
                "train_df": frame,
                "train_loader": SimpleNamespace(dataset=dataset),
                "val_df": pd.DataFrame({"id": ["v"], "has_cactus": [1]}),
            },
            test_data={"test_ids": ["t"]},
        )
    if task_id == "denoising-dirty-documents":
        image = np.arange(4).reshape(2, 2)
        return SimpleNamespace(
            train_data=[(image, image + 1, "a"), (image, image + 1, "a")],
            test_data=[(image + 2, image + 3, "v")],
        )
    if task_id == "jigsaw-toxic-comment-classification-challenge":
        frame = pd.DataFrame(
            {
                "id": ["v", "a", "b", "c", "d"],
                "comment_text": ["valid", "same  text", "same text", "rare", "plain"],
                "toxic": [0, 0, 0, 1, 0],
                "threat": [0, 0, 0, 1, 0],
                "fold": [0, 1, 1, 2, 2],
            }
        )
        return SimpleNamespace(
            train_data={"train_df": frame, "label_cols": ["toxic", "threat"]},
            test_data={"test_df": "sentinel"},
        )
    if task_id == "leaf-classification":
        return SimpleNamespace(
            train_data={
                "X_train": np.asarray([[1, 2], [1, 2], [3, 4]], dtype=float),
                "y_train": np.asarray([0, 0, 1]),
                "X_val": np.asarray([[9, 9]], dtype=float),
                "y_val": np.asarray([1]),
                "class_weights": np.asarray([1.0, 1.0]),
            },
            test_data={"X_test": "sentinel"},
        )
    if task_id == "nomad2018-predict-transparent-conductors":
        return SimpleNamespace(
            train_data={
                "X_train": pd.DataFrame({"a": [0, 0, 1, 2], "b": [1, 1, 2, 3]}),
                "y1_train": pd.Series([0.0, 0.0, 1.0, 2.0]),
                "y2_train": pd.Series([0.1, 0.1, 1.1, 2.1]),
                "X_val": pd.DataFrame({"a": [9], "b": [9]}),
                "y1_val": pd.Series([9.0]),
                "y2_val": pd.Series([8.0]),
                "X_full": pd.DataFrame(),
                "y1_full": pd.Series(dtype=float),
                "y2_full": pd.Series(dtype=float),
            },
            test_data={"X_test": "sentinel"},
        )
    if task_id == "spooky-author-identification":
        return SimpleNamespace(
            train_data={
                "X_train": np.asarray(["same text", "same  text", "rare", "common"], dtype=object),
                "y_train": np.asarray([0, 0, 1, 0]),
                "X_val": np.asarray(["valid"], dtype=object),
                "y_val": np.asarray([1]),
                "X_holdout": np.asarray(["hold"], dtype=object),
                "y_holdout": np.asarray([0]),
            },
            test_data={"X_test": "sentinel"},
        )
    if task_id == "text-normalization-challenge-english-language":
        tables = {
            name: {"ctx": Counter({"target": 3, "other": 1})}
            for name in ("mem_counts", "left_counts", "right_counts", "tri_counts")
        }
        return SimpleNamespace(
            train_data={
                **tables,
                "val_df": pd.DataFrame({"before": ["v"], "after": ["valid"]}),
            },
            test_data=pd.DataFrame({"before": ["t"]}),
        )
    if task_id == "text-normalization-challenge-russian-language":
        sentence_ids = np.asarray([0, 1, 1, 2, 3, 5])
        base = np.asarray([[0], [1], [1], [2], [3], [5]])
        return SimpleNamespace(
            train_data={
                "X_word": base.copy(),
                "X_suffix": base.copy(),
                "X_prefix": base.copy(),
                "X_case": base.copy(),
                "X_uidx": base.copy(),
                "y_norm": np.asarray([0, 1, 1, 2, 2, 5]),
                "y_class": np.asarray([0, 1, 1, 2, 2, 5]),
                "sentence_ids": sentence_ids,
                "val_sentence_ids": {0, 5},
            },
            test_data={"test_ambig": "sentinel"},
        )
    raise AssertionError(task_id)


@pytest.mark.parametrize(
    ("task_id", "variant_id"),
    [
        (task, _variant.variant_id)
        for task in JSMB_TASKS
        for slot in (0, 1)
        for _variant in variant_catalog(ProposalContext(task, "black", slot))[:1]
    ],
)
def test_every_reviewed_recipe_preserves_validation_and_test_semantics(
    task_id: str,
    variant_id: str,
) -> None:
    loader = _synthetic_loader(task_id)
    before = _snapshot_immutable(task_id, loader)
    _run_helper(variant_id, loader)
    _assert_immutable(task_id, loader, before)


def test_unknown_helper_and_provider_failure_code_are_closed() -> None:
    with pytest.raises(LoaderCompilerError):
        reviewed_helper_source("arbitrary.python.v1")
    context = ProposalContext(
        task_id="leaf-classification", stage="black", slot=0
    )
    with pytest.raises(LoaderCompilerError, match="failure code"):
        compile_provider_failure_abstention(
            reference_dir=REFERENCE_ROOT,
            context=context,
            provider_failure_code="raw exception text",
        )


def _run_spooky_source_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    csv_text: str | None,
    content_sha256: str | None = None,
) -> tuple[SimpleNamespace, dict[str, object]]:
    workspace = tmp_path / "workspace"
    memory = workspace / "memory_tree"
    memory.mkdir(parents=True)
    node_id = "noderedsource1"
    runtime = workspace / f"code_{node_id}.py"
    selected_loader = workspace / f"code_{node_id}_dataloader.py"
    runtime.write_text("# assembled runtime\n", encoding="utf-8")
    selected_loader.write_text("# exact selected loader\n", encoding="utf-8")
    data_link: dict[str, object] = {}
    if csv_text is not None:
        source = tmp_path / "approved.csv"
        source.write_text(csv_text, encoding="utf-8")
        actual_content_sha256 = sha256_text(csv_text)
        description = {
            "approval_sha256": "b" * 64,
            "candidate_id": "source_" + "a" * 64,
            "content_sha256": content_sha256 or actual_content_sha256,
            "license": "cc-by-4.0",
            "materialized_path_sha256": sha256_json(
                {"absolute_materialization_path": str(source.resolve())}
            ),
            "overlap_audit_passed": True,
            "producer_identity": "datamaster_compatible_catalog_seed",
            "seed_sha256": "c" * 64,
            "task_id": "spooky-author-identification",
        }
        data_link[source.name] = {
            "dataset_id": 1,
            "path": str(source.resolve()),
            "init_description": json.dumps(
                description, sort_keys=True, separators=(",", ":")
            ),
            "comment": [],
        }
    (memory / "data_link.json").write_text(
        json.dumps(data_link, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    encoder = SimpleNamespace(
        classes_=np.asarray(["EAP", "HPL", "MWS"]),
        transform=lambda values: np.asarray(
            [["EAP", "HPL", "MWS"].index(str(value)) for value in values]
        ),
    )
    loader = SimpleNamespace(
        label_encoder=encoder,
        train_data={
            "X_train": np.asarray(["existing"], dtype=object),
            "y_train": np.asarray([0]),
            "X_val": np.asarray(["validation"], dtype=object),
            "y_val": np.asarray([1]),
            "X_holdout": np.asarray(["holdout"], dtype=object),
            "y_holdout": np.asarray([2]),
        },
        test_data={"X_test": np.asarray(["test"], dtype=object)},
    )
    immutable = _snapshot_immutable("spooky-author-identification", loader)
    namespace = {"np": np, "pd": pd, "__file__": str(runtime)}
    exec(reviewed_helper_source(SPOOKY_APPROVED_SOURCE_VARIANT), namespace)
    monkeypatch.chdir(workspace)
    namespace["_jsmb_apply_compiled_recipe"](loader)
    _assert_immutable("spooky-author-identification", loader, immutable)
    marker_path = workspace / SOURCE_USAGE_MARKER_DIRECTORY / f"{node_id}.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    claimed = marker.pop("marker_sha256")
    assert claimed == sha256_json(marker)
    marker["marker_sha256"] = claimed
    assert marker["producer_identity"] == SOURCE_USAGE_MARKER_PRODUCER
    return loader, marker


def test_spooky_red_adapter_appends_only_new_training_rows_and_writes_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loader, marker = _run_spooky_source_helper(
        tmp_path,
        monkeypatch,
        csv_text="text,author\nnew one,HPL\nexisting,EAP\nnew one,HPL\nnew two,MWS\n",
    )
    assert loader.train_data["X_train"].tolist() == ["existing", "new one", "new two"]
    assert loader.train_data["y_train"].tolist() == [0, 1, 2]
    assert marker["status"] == "applied"
    assert marker["rows_added"] == 2
    assert marker["candidate_id"] == "source_" + "a" * 64
    assert marker["source_csv_sha256"] == sha256_text(
        "text,author\nnew one,HPL\nexisting,EAP\nnew one,HPL\nnew two,MWS\n"
    )


@pytest.mark.parametrize(
    ("csv_text", "expected_status"),
    [
        (None, "no_source"),
        ("text,author\nexternal,UNKNOWN\n", "incompatible"),
        ("external,EAP\nanother,HPL\n", "applied"),
    ],
)
def test_spooky_red_adapter_has_deterministic_abstention_and_safe_no_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    csv_text: str | None,
    expected_status: str,
) -> None:
    loader, marker = _run_spooky_source_helper(
        tmp_path, monkeypatch, csv_text=csv_text
    )
    assert marker["status"] == expected_status
    if expected_status == "applied":
        assert loader.train_data["X_train"].tolist() == ["existing", "external", "another"]
    else:
        assert loader.train_data["X_train"].tolist() == ["existing"]
        assert marker["rows_added"] == 0


def test_spooky_red_adapter_rejects_tampered_approved_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="content binding changed"):
        _run_spooky_source_helper(
            tmp_path,
            monkeypatch,
            csv_text="text,author\nexternal,EAP\n",
            content_sha256="0" * 64,
        )
