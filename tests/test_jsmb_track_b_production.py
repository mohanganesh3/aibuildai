from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.jsmb_aopen import TaskContext, build_mock_transport
from src.jsmb_aopen_runner import (
    FinalizationResult,
    PublicEvaluation,
    run_aopen_profile,
)
from src.jsmb_track_b import canonical_json, stable_hash
from src.jsmb_track_b_production import (
    AOpenBundleCandidateProvider,
    DeterministicDataStateProvider,
    PreparedPublicProvider,
    SCHEMA_VERSION,
    TrackBProductionConfig,
    TrackBProductionError,
    build_production_runner,
    external_artifact_record,
    hard_timeout_physical_executor,
    main,
)
from src.jsmb_track_b_runner import (
    EXPECTED_PHYSICAL_CELLS,
    LOCKED_DATA_STATES,
    LOCKED_MODEL_STATES,
    LOCKED_TASKS,
    LOCKED_TRAINING_SEEDS,
    PhysicalCellIdentity,
    TrackBExecutionRequest,
    default_physical_executor,
)
TASK_CONTEXTS = {
    "jigsaw-toxic-comment-classification-challenge": TaskContext(
        "jigsaw-toxic-comment-classification-challenge",
        "text_classification",
        "classification",
        "mean_columnwise_roc_auc",
        "maximize",
    ),
    "nomad2018-predict-transparent-conductors": TaskContext(
        "nomad2018-predict-transparent-conductors",
        "tabular",
        "regression",
        "mean_columnwise_rmsle",
        "minimize",
    ),
    "leaf-classification": TaskContext(
        "leaf-classification",
        "tabular",
        "classification",
        "multiclass_log_loss",
        "minimize",
    ),
    "text-normalization-challenge-russian-language": TaskContext(
        "text-normalization-challenge-russian-language",
        "token_normalization",
        "sequence",
        "token_accuracy",
        "maximize",
    ),
}


def _write_csv(path: Path, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _csv_bytes(columns, rows) -> bytes:
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return text.getvalue().encode("utf-8")


def _public(data_root: Path, task_id: str) -> Path:
    path = data_root / task_id / "prepared" / "public"
    path.mkdir(parents=True)
    (path / "description.md").write_text(
        f"# {task_id}\nPrepared-public unit fixture.\n", encoding="utf-8"
    )
    return path


def _make_jigsaw(data_root: Path) -> None:
    task = "jigsaw-toxic-comment-classification-challenge"
    public = _public(data_root, task)
    targets = (
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
    )
    rows = []
    for index in range(12):
        labels = [int((index >> (offset % 3)) & 1) for offset in range(6)]
        rows.append([f"tr{index}", f"Comment URL 123 row {index}", *labels])
    tests = [["te0", "calm text"], ["te1", "different text"]]
    _write_csv(public / "train.csv", ["id", "comment_text", *targets], rows)
    _write_csv(public / "test.csv", ["id", "comment_text"], tests)
    _write_csv(
        public / "sample_submission.csv",
        ["id", *targets],
        [[row[0], *([0.5] * 6)] for row in tests],
    )


def _make_leaf(data_root: Path) -> None:
    task = "leaf-classification"
    public = _public(data_root, task)
    rows = [
        [index, "A" if index % 2 == 0 else "B", index / 10, index % 3]
        for index in range(6)
    ]
    tests = [[20, 0.25, 1], [21, 0.75, 2]]
    _write_csv(public / "train.csv", ["id", "species", "f1", "f2"], rows)
    _write_csv(public / "test.csv", ["id", "f1", "f2"], tests)
    _write_csv(
        public / "sample_submission.csv",
        ["id", "A", "B"],
        [[20, 0.5, 0.5], [21, 0.5, 0.5]],
    )


def _make_nomad(data_root: Path) -> None:
    task = "nomad2018-predict-transparent-conductors"
    public = _public(data_root, task)
    targets = ("formation_energy_ev_natom", "bandgap_energy_ev")
    rows = [
        [index, index % 4 + 1, index / 10, 0.1 + index / 20, 1.0 + index / 10]
        for index in range(6)
    ]
    tests = [[20, 2, 0.25], [21, 3, 0.75]]
    _write_csv(public / "train.csv", ["id", "spacegroup", "feature", *targets], rows)
    _write_csv(public / "test.csv", ["id", "spacegroup", "feature"], tests)
    _write_csv(
        public / "sample_submission.csv",
        ["id", *targets],
        [[20, 0.2, 1.1], [21, 0.3, 1.2]],
    )


def _make_russian(data_root: Path) -> None:
    task = "text-normalization-challenge-russian-language"
    public = _public(data_root, task)
    train = []
    before = ("Один", "Два")
    for sentence in range(3):
        for token, value in enumerate(before):
            train.append([sentence, token, "PLAIN", value, value.casefold()])
    test = [[7, 0, before[0]], [7, 1, before[1]]]
    sample = [[f"{row[0]}_{row[1]}", row[2].casefold()] for row in test]
    for path, member, columns, rows in (
        (
            public / "ru_train.csv.zip",
            "ru_train.csv",
            ["sentence_id", "token_id", "class", "before", "after"],
            train,
        ),
        (
            public / "ru_test_2.csv.zip",
            "ru_test_2.csv",
            ["sentence_id", "token_id", "before"],
            test,
        ),
        (
            public / "ru_sample_submission_2.csv.zip",
            "ru_sample_submission_2.csv",
            ["id", "after"],
            sample,
        ),
    ):
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(member, _csv_bytes(columns, rows))


def _make_public_data(root: Path) -> None:
    root.mkdir()
    _make_jigsaw(root)
    _make_leaf(root)
    _make_nomad(root)
    _make_russian(root)


def _costs() -> dict[str, float]:
    return {"process_cpu_s": 0.0, "wall_s": 0.0, "max_rss_mb": 1.0, "gpu_s": 0.0}


def _make_bundle(root: Path, context: TaskContext, seed: int, *, real_mode: bool = True) -> None:
    output = root / context.task_id / f"agent-seed-{seed}"

    def evaluator(request):
        # Make rung one best wherever the allowlisted preset has three rungs;
        # the production provider must use real public tuning history, not
        # silently compile every model state at rung zero.
        rung_score = {0: 0.0, 1: 1.0, 2: -1.0}[request.candidate.tuning_rung]
        value = rung_score if request.task.metric_direction == "maximize" else -rung_score
        return PublicEvaluation.success(
            metric_value=value,
            oof_predictions=[value, float(request.agent_seed)],
            costs=_costs(),
        )

    def finalizer(request):
        return FinalizationResult.create(
            oof_predictions=request.selected_public_evaluation.oof_predictions,
            costs=_costs(),
        )

    run_aopen_profile(
        context,
        seed,
        output,
        public_evaluator=evaluator,
        evaluator_sha256=stable_hash({"test": "evaluator-v1"}),
        finalizer=finalizer,
        finalizer_sha256=stable_hash({"test": "finalizer-v1"}),
        planner_mode="manager_designer" if real_mode else "deterministic_mock",
        planner_transport=build_mock_transport(context, seed) if real_mode else None,
    )


def _make_bundles(root: Path) -> None:
    root.mkdir()
    for context in TASK_CONTEXTS.values():
        for seed in (0, 1, 2):
            _make_bundle(root, context, seed)


def _write_external(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(record) + b"\n")


def _make_external(root: Path) -> None:
    root.mkdir()
    for task in LOCKED_TASKS:
        for state in ("external_source_1", "external_source_2"):
            record = external_artifact_record(
                task_id=task,
                data_state=state,
                decision="abstained",
                source_id=f"abstain.{task}.{state}",
                license_id=None,
                approved=False,
                overlap_audit_passed=False,
                is_competition_rehost=False,
                contains_test_labels=False,
                train_inputs=[],
                train_targets=[],
                reason="The frozen source-admission stage recorded no eligible external rows.",
            )
            _write_external(root / task / f"{state}.json", record)


def _write_config(
    path: Path, *, data: Path, aopen: Path, external: Path, output: Path, workers: int = 1
) -> None:
    value = {
        "schema_version": SCHEMA_VERSION,
        "data_root": str(data),
        "aopen_root": str(aopen),
        "external_root": str(external),
        "output_root": str(output),
        "worker_count": workers,
        "threads_per_worker": 1,
    }
    path.write_bytes(canonical_json(value) + b"\n")


@pytest.fixture(scope="module")
def production_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("jsmb-track-b-production")
    data, aopen, external = root / "data", root / "aopen", root / "external"
    _make_public_data(data)
    _make_bundles(aopen)
    _make_external(external)
    return root, data, aopen, external


def test_production_composition_uses_real_bundles_all_states_and_hard_timeout_executor(
    production_fixture,
):
    root, data, aopen, external = production_fixture
    config_path = root / "production.json"
    output = root / "physical-run"
    _write_config(config_path, data=data, aopen=aopen, external=external, output=output)
    config = TrackBProductionConfig.from_file(config_path)
    runner = build_production_runner(config)

    assert len(runner.expected_cells()) == EXPECTED_PHYSICAL_CELLS == 480
    assert runner.providers.executor is hard_timeout_physical_executor
    assert runner.invocation["tasks"] == list(LOCKED_TASKS)
    assert runner.invocation["model_states"] == list(LOCKED_MODEL_STATES)
    assert runner.invocation["data_states"] == list(LOCKED_DATA_STATES)
    assert runner.invocation["training_seeds"] == list(LOCKED_TRAINING_SEEDS)

    task = LOCKED_TASKS[0]
    base = runner.providers.public_data(task, 17)
    states = {
        state: runner.providers.data_state(task, state, 17, base)
        for state in LOCKED_DATA_STATES
    }
    assert len({value.data_sha256 for value in states.values()}) == 8
    assert len(states["augmentation"].training.train_targets) == 2 * len(
        base.training.train_targets
    )
    for value in states.values():
        value.validate()

    candidates = [runner.providers.candidate(task, model, 17) for model in LOCKED_MODEL_STATES]
    assert [candidate.candidate_id for candidate in candidates] == list(LOCKED_MODEL_STATES)
    assert len({candidate.artifact_hashes["plugin_py"] for candidate in candidates}) == 5
    assert all(candidate.tuning_rung == 1 for candidate in candidates)

    # Exercise the real public-only executor once for every Track-B modality.
    for task_id in LOCKED_TASKS:
        cell = PhysicalCellIdentity(task_id, "anchor", "original", 17)
        state, candidate, _inputs, _input_hash = runner._prepare(cell)
        result = default_physical_executor(
            TrackBExecutionRequest(
                cell=cell,
                task=state.task,
                training=state.training,
                candidate=candidate,
                threads=1,
            )
        )
        assert np.isfinite(result.validation_metric)
        assert result.fold_sha256 == state.training.fold_sha256

    # One atomic production cell survives a fresh composition without refit.
    cell = runner.expected_cells()[0]
    with runner._cell_lock(cell):
        first = runner._execute_cell(cell)
    record_bytes = (runner.cells_root / cell.cell_id / "record.json").read_bytes()
    resumed = build_production_runner(config)
    with resumed._cell_lock(cell):
        second = resumed._verify_terminal(cell)
    assert first == second
    assert (resumed.cells_root / cell.cell_id / "record.json").read_bytes() == record_bytes
    assert resumed.invocation_sha256 == runner.invocation_sha256


def test_used_external_source_is_appended_and_tamper_fails_closed(
    production_fixture, tmp_path: Path
):
    _root, data, _aopen, existing_external = production_fixture
    external = tmp_path / "external"
    _make_external(external)
    task = "leaf-classification"
    used = external_artifact_record(
        task_id=task,
        data_state="external_source_1",
        decision="used",
        source_id="uci.approved.leaf.extra",
        license_id="cc-by-4.0",
        approved=True,
        overlap_audit_passed=True,
        is_competition_rehost=False,
        contains_test_labels=False,
        train_inputs=[[0.33, 1.0], [0.66, 2.0]],
        train_targets=["A", "B"],
        reason="Two admitted public training rows passed the frozen overlap audit.",
    )
    artifact = external / task / "external_source_1.json"
    _write_external(artifact, used)

    public = PreparedPublicProvider(data)
    provider = DeterministicDataStateProvider(external)
    base = public(task, 17)
    state = provider(task, "external_source_1", 17, base)
    assert len(state.training.train_targets) == len(base.training.train_targets) + 2
    state.validate()

    tampered = dict(used)
    tampered["reason"] = "changed after admission"
    _write_external(artifact, tampered)
    with pytest.raises(TrackBProductionError, match="content hash"):
        DeterministicDataStateProvider(external)

    assert existing_external.is_dir()  # module fixture remains immutable for other tests


def test_mock_mode_bundle_and_missing_external_evidence_are_rejected(tmp_path: Path):
    aopen = tmp_path / "aopen"
    aopen.mkdir()
    context = TASK_CONTEXTS[LOCKED_TASKS[0]]
    _make_bundle(aopen, context, 0, real_mode=False)
    with pytest.raises(TrackBProductionError, match="real manager_designer"):
        AOpenBundleCandidateProvider(aopen)

    external = tmp_path / "external"
    external.mkdir()
    with pytest.raises(TrackBProductionError, match="missing"):
        DeterministicDataStateProvider(external)


def test_config_rejects_output_inside_immutable_data_root(production_fixture):
    root, data, aopen, external = production_fixture
    path = root / "bad-overlap.json"
    _write_config(
        path,
        data=data,
        aopen=aopen,
        external=external,
        output=data / "forbidden-output",
    )
    with pytest.raises(TrackBProductionError, match="must not overlap"):
        TrackBProductionConfig.from_file(path)


def test_cli_validate_preflights_exact_frame(production_fixture, capsys):
    root, data, aopen, external = production_fixture
    path = root / "cli-production.json"
    _write_config(
        path,
        data=data,
        aopen=aopen,
        external=external,
        output=root / "cli-physical-run",
    )
    assert main(["--config", str(path), "validate"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["expected_cells"] == 480
    assert payload["worker_count"] == 1
