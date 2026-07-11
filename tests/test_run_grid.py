from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import run_grid


def write_tiny_sources(tmp_path: Path) -> tuple[dict, Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    labels = ["A", "B", "C"]
    train = pd.DataFrame(
        [
            {
                "id": f"id-{index:03d}",
                "text": (
                    f"class {labels[index % 3]} unique training sentence number {index} "
                    f"with stable lexical material token{index}"
                ),
                "author": labels[index % 3],
            }
            for index in range(30)
        ]
    )
    test = pd.DataFrame(
        {
            "id": ["test-0", "test-1"],
            "text": [
                "held out public test sentence alpha beta gamma delta",
                "another held out public test sentence epsilon zeta eta theta",
            ],
        }
    )
    train.to_csv(data_dir / "train.csv", index=False)
    test.to_csv(data_dir / "test.csv", index=False)
    spec = {
        "task": "tiny",
        "data_dir": str(data_dir),
        "metric": "logloss",
        "n_folds": 5,
        "seeds": [0, 1, 2],
        "fold_seed": 42,
        "data_seed": 20260710,
        "text_column": "text",
        "label_column": "author",
        "id_column": "id",
        "val_hash_file": str(tmp_path / "out" / "tiny_val.sha256"),
        "rows": {"anchor": {"kind": "fake", "params": {}}},
        "columns": {
            "D0_baseline": {"op": "none"},
            "D1_clean": {"op": "clean_dedup"},
            "D2_lenfilter": {"op": "length_filter", "min_chars": 1, "max_chars": 500},
            "D3_concat": {"op": "within_author_concat", "pairs_frac": 0.5},
            "D4_external": {"op": "gutenberg_external", "ratio": 0.5},
        },
        "external": {"dedup_ngram": 8},
        "external_data_confirmed_legal": False,
    }
    spec_path = tmp_path / "grid.yaml"
    spec_path.write_text("task: placeholder\n", encoding="utf-8")
    return spec, spec_path


def test_source_schema_ids_and_folds_are_immutable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec, _ = write_tiny_sources(tmp_path)
    canonical, test, hashes = run_grid.load_sources(spec)
    manifest, classes, fold_hash = run_grid.build_fold_manifest(
        canonical, spec, hashes["train"]
    )
    assert classes == ["A", "B", "C"]
    assert manifest["position"].tolist() == list(range(30))
    assert manifest["fold_id"].value_counts().sort_index().tolist() == [6] * 5
    assert manifest["original_id"].is_unique
    second, _, second_hash = run_grid.build_fold_manifest(
        canonical, spec, hashes["train"]
    )
    pd.testing.assert_frame_equal(manifest, second)
    assert fold_hash == second_hash

    with pytest.raises(RuntimeError, match="VALIDATION HASH MISMATCH"):
        run_grid.build_fold_manifest(canonical, spec, "0" * 64)

    assert len(test) == 2


def test_normalized_duplicate_group_never_crosses_validation_folds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec, _ = write_tiny_sources(tmp_path)
    train_path = Path(spec["data_dir"]) / "train.csv"
    train = pd.read_csv(train_path)
    duplicate = train.iloc[[0]].copy()
    duplicate["id"] = "duplicate-id"
    duplicate["text"] = "  " + duplicate.iloc[0]["text"] + "  "
    train = pd.concat([train, duplicate], ignore_index=True)
    train.to_csv(train_path, index=False)
    spec["fold_grouping"] = "normalized_text"
    canonical, _, hashes = run_grid.load_sources(spec)
    manifest, _, _ = run_grid.build_fold_manifest(canonical, spec, hashes["train"])
    duplicate_positions = canonical.loc[
        canonical["original_id"].isin(["id-000", "duplicate-id"]), "position"
    ]
    duplicate_folds = manifest.loc[
        manifest["position"].isin(duplicate_positions), "fold_id"
    ]
    assert duplicate_folds.nunique() == 1
    report = run_grid.audit_cross_fold_duplicates(canonical, manifest, spec)
    assert report["normalized_duplicate_groups"] == 1
    assert report["cross_fold_duplicate_groups"] == 0


def test_grouped_folds_reject_conflicting_duplicate_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec, _ = write_tiny_sources(tmp_path)
    train_path = Path(spec["data_dir"]) / "train.csv"
    train = pd.read_csv(train_path)
    train.loc[1, "text"] = train.loc[0, "text"]
    assert train.loc[1, "author"] != train.loc[0, "author"]
    train.to_csv(train_path, index=False)
    spec["fold_grouping"] = "normalized_text"
    canonical, _, hashes = run_grid.load_sources(spec)
    with pytest.raises(RuntimeError, match="conflicting labels"):
        run_grid.build_fold_manifest(canonical, spec, hashes["train"])


def test_original_id_prefix_builds_exact_leave_one_group_out_folds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec, _ = write_tiny_sources(tmp_path)
    train_path = Path(spec["data_dir"]) / "train.csv"
    train = pd.read_csv(train_path)
    train["id"] = [f"video{index // 6}:{index:03d}" for index in range(len(train))]
    train.to_csv(train_path, index=False)
    spec.update(
        fold_grouping="original_id_prefix",
        fold_group_delimiter=":",
        require_one_group_per_fold=True,
    )
    canonical, _, hashes = run_grid.load_sources(spec)
    manifest, _, _ = run_grid.build_fold_manifest(canonical, spec, hashes["train"])
    joined = manifest.assign(
        group=manifest["original_id"].astype(str).str.split(":").str[0]
    )
    assert joined.groupby("group")["fold_id"].nunique().eq(1).all()
    assert joined.groupby("fold_id")["group"].nunique().tolist() == [1] * 5
    assert sorted(joined.groupby("fold_id").size().tolist()) == [6] * 5

    broken = copy.deepcopy(spec)
    broken["n_folds"] = 4
    broken["val_hash_file"] = str(tmp_path / "out" / "broken.sha256")
    with pytest.raises(RuntimeError, match="exactly n_folds"):
        run_grid.build_fold_manifest(canonical, broken, hashes["train"])


def test_scientific_hash_excludes_only_manual_gate_and_runner_hash_is_pinned(tmp_path):
    spec, _ = write_tiny_sources(tmp_path)
    original = run_grid.scientific_spec_hash(spec)
    spec["external_data_confirmed_legal"] = True
    assert run_grid.scientific_spec_hash(spec) == original
    spec["columns"]["D1_clean"]["new_parameter"] = 1
    assert run_grid.scientific_spec_hash(spec) != original
    assert len(run_grid.runner_implementation_hash()) == 64


def test_component_hashes_keep_controlled_bridge_separate_from_aibuildai():
    controlled = run_grid.cell_component_hashes(
        {"kind": "algorithm_plugin", "params": {"sha256": "a" * 64}},
        {"op": "datamaster_loader_plugin", "sha256": "b" * 64},
    )
    assert controlled == {
        "controlled_bridge_algorithm": "a" * 64,
        "datamaster_loader": "b" * 64,
    }
    aibuildai = run_grid.cell_component_hashes(
        {"kind": "aibuildai_plugin", "params": {"sha256": "c" * 64}},
        {"op": "none"},
    )
    assert aibuildai == {"aibuildai_algorithm": "c" * 64}


def test_partial_null_id_and_null_test_text_are_rejected(tmp_path):
    spec, _ = write_tiny_sources(tmp_path)
    train_path = Path(spec["data_dir"]) / "train.csv"
    train = pd.read_csv(train_path)
    train.loc[0, "id"] = np.nan
    train.to_csv(train_path, index=False)
    with pytest.raises(ValueError, match="ID column.*nulls"):
        run_grid.load_sources(spec)

    spec, _ = write_tiny_sources(tmp_path / "fresh")
    test_path = Path(spec["data_dir"]) / "test.csv"
    test = pd.read_csv(test_path)
    test.loc[0, "text"] = np.nan
    test.to_csv(test_path, index=False)
    with pytest.raises(ValueError, match="test text"):
        run_grid.load_sources(spec)


def test_all_in_place_states_are_fold_local_and_deterministic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec, _ = write_tiny_sources(tmp_path)
    canonical, _, hashes = run_grid.load_sources(spec)
    manifest, _, _ = run_grid.build_fold_manifest(canonical, spec, hashes["train"])
    val_positions = manifest.loc[manifest["fold_id"] == 0, "position"].to_numpy()
    train_positions = manifest.loc[manifest["fold_id"] != 0, "position"].to_numpy()
    train_fold, val_fold = canonical.iloc[train_positions], canonical.iloc[val_positions]
    train_ids = set(train_fold["original_id"])
    val_ids = set(val_fold["original_id"])

    hashes_by_column = {}
    for column in ("D0_baseline", "D1_clean", "D2_lenfilter", "D3_concat"):
        state, state_hash = run_grid.build_training_state(
            train_fold, column, spec["columns"][column], spec, 0, None
        )
        run_grid.validate_training_ancestry(state, train_ids, val_ids)
        assert not set(state["original_id"]) & val_ids
        assert not any(set(str(value).split("|")) & val_ids for value in state["parent_ids"])
        repeated, repeated_hash = run_grid.build_training_state(
            train_fold, column, spec["columns"][column], spec, 0, None
        )
        pd.testing.assert_frame_equal(state, repeated)
        assert state_hash == repeated_hash
        hashes_by_column[column] = state_hash
    assert len(set(hashes_by_column.values())) == 2  # D0/D1/D2 are identity here; D3 augments.


def test_data_seed_namespace_reuses_exact_data_state_across_named_specs(tmp_path):
    spec, _ = write_tiny_sources(tmp_path)
    canonical, _, _ = run_grid.load_sources(spec)
    train_fold = canonical.iloc[:24]
    column = spec["columns"]["D3_concat"]

    first_spec = copy.deepcopy(spec)
    first_spec.update(task="first_product_view", data_seed_namespace="shared-task")
    second_spec = copy.deepcopy(spec)
    second_spec.update(task="second_product_view", data_seed_namespace="shared-task")
    first, first_hash = run_grid.build_training_state(
        train_fold, "D3_concat", column, first_spec, 0, None
    )
    second, second_hash = run_grid.build_training_state(
        train_fold, "D3_concat", column, second_spec, 0, None
    )
    pd.testing.assert_frame_equal(first, second)
    assert first_hash == second_hash

    distinct_spec = copy.deepcopy(spec)
    distinct_spec["task"] = "different-seed-domain"
    distinct, distinct_hash = run_grid.build_training_state(
        train_fold, "D3_concat", column, distinct_spec, 0, None
    )
    assert distinct_hash != first_hash
    assert not distinct.equals(first)


def test_external_gate_precedes_any_network_or_cache_work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec, _ = write_tiny_sources(tmp_path)
    canonical, test, hashes = run_grid.load_sources(spec)
    with pytest.raises(RuntimeError, match="EXTERNAL RULES GATE CLOSED"):
        run_grid.load_external_pool(spec, canonical, test, hashes)
    assert not Path("out/tiny_cache").exists()


def test_approved_external_csv_is_hash_pinned_filtered_and_fold_local(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    spec, _ = write_tiny_sources(tmp_path)
    canonical, target_test, hashes = run_grid.load_sources(spec)
    source = pd.DataFrame(
        [
            {"id": "a0", "text": "safe external alpha corpus wording", "label": "A"},
            {"id": "a1", "text": "SAFE   EXTERNAL ALPHA CORPUS WORDING", "label": "A"},
            {"id": "b0", "text": "safe external beta corpus wording", "label": "B"},
            {"id": "c0", "text": "safe external gamma corpus wording", "label": "C"},
            {
                "id": "overlap",
                "text": canonical.iloc[0]["text"],
                "label": "A",
            },
        ]
    )
    source_path = tmp_path / "external.csv"
    source.to_csv(source_path, index=False, lineterminator="\n")
    source_sha = run_grid.sha256_file(source_path)
    source_manifest_path = tmp_path / "external.manifest.json"
    source_manifest_path.write_text(
        json.dumps({"train_csv_sha256": source_sha}) + "\n", encoding="utf-8"
    )
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(
        json.dumps(
            {
                "state": "complete",
                "decision": "select",
                "selected_candidate_id": "uci:999",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    approval_path = tmp_path / "approval.yaml"
    approval_path.write_text(
        "approved: true\napprover: test\napproved_at: now\n"
        "rules_url: https://example.invalid/rules\ninterpretation: test fixture\n",
        encoding="utf-8",
    )
    spec["columns"] = {
        "D4_external": {
            "op": "approved_external_csv",
            "source_id": "fixture",
            "ratio": 0.5,
            "source_manifest_sha256": run_grid.sha256_file(source_manifest_path),
        }
    }
    spec["external_data_confirmed_legal"] = True
    spec["external_approval_file"] = str(approval_path)
    spec["external"] = {
        "source_id": "fixture",
        "source_train_csv": str(source_path),
        "source_train_sha256": source_sha,
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": run_grid.sha256_file(source_manifest_path),
        "selection_manifest": str(selection_path),
        "selection_manifest_sha256": run_grid.sha256_file(selection_path),
        "expected_selection": "uci:999",
        "text_column": "text",
        "label_column": "label",
        "id_column": "id",
        "label_map": {"A": "A", "B": "B", "C": "C"},
        "dedup_ngram": 8,
    }
    pool = run_grid.load_external_pool(spec, canonical, target_test, hashes)
    assert sorted(pool["source_row_id"].tolist()) == ["a0", "b0", "c0"]
    assert not set(pool["text"].map(run_grid.norm_text).str.casefold()) & set(
        canonical["text"].map(run_grid.norm_text).str.casefold()
    )
    meta = json.loads(
        Path("out/tiny_cache/approved_external_pool.meta.json").read_text()
    )
    assert meta["source_rows"] == 5
    assert meta["accepted_rows"] == 3
    assert meta["rejected_counts"] == {
        "source_normalized_duplicate": 1,
        "target_exact_overlap": 1,
    }

    manifest, _, _ = run_grid.build_fold_manifest(canonical, spec, hashes["train"])
    train_pos = manifest.loc[manifest["fold_id"] != 0, "position"].to_numpy()
    val_pos = manifest.loc[manifest["fold_id"] == 0, "position"].to_numpy()
    state, _ = run_grid.build_training_state(
        canonical.iloc[train_pos],
        "D4_external",
        spec["columns"]["D4_external"],
        spec,
        0,
        pool,
    )
    run_grid.validate_training_ancestry(
        state,
        set(canonical.iloc[train_pos]["original_id"]),
        set(canonical.iloc[val_pos]["original_id"]),
    )
    assert "external" in set(state["source"])


def external_row(text: str, external_id: str = "gutenberg:1:x") -> dict:
    return {
        "external_id": external_id,
        "original_id": external_id,
        "text": text,
        "label": "A",
        "source": "external",
        "parent_ids": external_id,
        "book_id": 1,
        "book_title": "Book",
        "download_url": "https://example.invalid/book.txt",
        "text_sha256": run_grid.sha256_bytes(text.encode("utf-8")),
    }


def test_external_validation_rejects_exact_short_and_eight_word_overlap():
    reference_texts = {"brief exact phrase"}
    reference_grams = {
        ("one", "two", "three", "four", "five", "six", "seven", "eight")
    }
    with pytest.raises(RuntimeError, match="exact-text contamination"):
        run_grid._validate_external_rows(
            [external_row("Brief exact phrase")], reference_grams, reference_texts, 8
        )
    with pytest.raises(RuntimeError, match="external contamination"):
        run_grid._validate_external_rows(
            [external_row("zero one two three four five six seven eight nine")],
            reference_grams,
            reference_texts,
            8,
        )
    safe = external_row("a safely different sentence with enough unrelated lexical material")
    run_grid._validate_external_rows([safe], reference_grams, reference_texts, 8)


def test_nonblocking_cell_claim_rejects_second_process(tmp_path):
    lock_path = tmp_path / "claim.lock"
    project_root = Path(run_grid.__file__).resolve().parents[1]
    script = (
        "from pathlib import Path\n"
        "from src.run_grid import file_lock\n"
        "try:\n"
        f"    with file_lock(Path({str(lock_path)!r}), blocking=False): pass\n"
        "except BlockingIOError:\n"
        "    raise SystemExit(73)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(project_root)
    with run_grid.file_lock(lock_path):
        blocked = subprocess.run([sys.executable, "-c", script], env=env, check=False)
    assert blocked.returncode == 73
    acquired = subprocess.run([sys.executable, "-c", script], env=env, check=False)
    assert acquired.returncode == 0


def test_primary_shards_are_disjoint_and_complete(tmp_path):
    spec, _ = write_tiny_sources(tmp_path)
    shards = [
        set(run_grid.select_cells(spec, f"{index}/5", None, None, None, "primary"))
        for index in range(5)
    ]
    assert sum(len(values) for values in shards) == 12
    assert len(set().union(*shards)) == 12
    assert all(shards[left].isdisjoint(shards[right]) for left in range(5) for right in range(left))


def test_tiny_end_to_end_oof_resume_validation_and_filtered_merge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec, _ = write_tiny_sources(tmp_path)
    spec["columns"] = {"D0_baseline": spec["columns"]["D0_baseline"]}
    canonical, _, source_hashes = run_grid.load_sources(spec)
    manifest, classes, fold_hash = run_grid.build_fold_manifest(
        canonical, spec, source_hashes["train"]
    )
    spec_hash = run_grid.stable_json_hash(spec)
    fitted_text_sets = []

    class FakeModel:
        classes_ = np.asarray([0, 1, 2])

        def fit(self, texts, labels):
            fitted_text_sets.append(set(map(str, texts)))
            return self

        def predict_proba(self, texts):
            return np.full((len(texts), 3), 1.0 / 3.0)

    monkeypatch.setattr(run_grid, "build_model", lambda *_args, **_kwargs: FakeModel())
    result = run_grid.run_cell(
        canonical,
        manifest,
        classes,
        fold_hash,
        source_hashes,
        spec,
        spec_hash,
        "anchor",
        "D0_baseline",
        0,
        1,
        None,
    )
    assert result["cv_logloss"] == pytest.approx(np.log(3.0))
    assert len(fitted_text_sets) == 5
    for fold, fitted in enumerate(fitted_text_sets):
        validation = set(
            canonical.iloc[
                manifest.loc[manifest["fold_id"] == fold, "position"].to_numpy()
            ]["text"]
        )
        assert fitted.isdisjoint(validation)

    class_to_int = {label: index for index, label in enumerate(classes)}
    y = canonical["label"].map(class_to_int).to_numpy()
    ids_hash = run_grid.stable_json_hash(canonical["original_id"].tolist())
    paths = run_grid.cell_paths("tiny", "anchor", "D0_baseline", 0)
    run_grid.validate_saved_cell(
        paths, len(canonical), classes, ids_hash, fold_hash, spec_hash, y
    )

    stale = dict(result)
    stale.update(row="stale", spec_hash="wrong")
    Path("out/tiny_cells/stale__D0_baseline__0.json").write_text(json.dumps(stale))
    merged = run_grid.aggregate_results(spec, spec_hash)
    assert list(merged[["row", "col", "seed"]].itertuples(index=False, name=None)) == [
        ("anchor", "D0_baseline", 0)
    ]

    oof = np.load(paths["oof"])
    oof[0] = [0.5, 0.25, 0.25]
    np.save(paths["oof"], oof, allow_pickle=False)
    with pytest.raises(RuntimeError, match="OOF content hash mismatch"):
        run_grid.validate_saved_cell(
            paths, len(canonical), classes, ids_hash, fold_hash, spec_hash, y
        )


def test_torch_runtime_configuration_is_idempotent_across_fold_calls():
    torch = pytest.importorskip("torch")
    previous = run_grid._TORCH_RUNTIME_THREADS
    if previous not in {None, 1}:
        pytest.skip(f"Torch runtime already configured with {previous} threads")
    texts = [
        f"class alpha token common sample {index}" if index % 2 == 0
        else f"class beta word shared example {index}"
        for index in range(16)
    ]
    labels = np.asarray([index % 2 for index in range(16)])
    params = {"svd_dim": 2, "hidden": 4, "epochs": 1, "lr": 0.001, "batch": 8}
    first = run_grid.fit_predict_mlp(
        texts, labels, texts[:4], params, 10, 2, 1, "cpu"
    )
    second = run_grid.fit_predict_mlp(
        texts, labels, texts[4:8], params, 11, 2, 1, "cpu"
    )
    assert first.shape == second.shape == (4, 2)
    assert torch.get_num_threads() == 1
    assert np.allclose(first.sum(axis=1), 1.0)
    assert np.allclose(second.sum(axis=1), 1.0)


def test_probability_normalization_removes_float32_row_sum_drift():
    raw = np.asarray(
        [[0.33333334, 0.33333334, 0.33333334], [0.1, 0.2, 0.70000005]],
        dtype=np.float32,
    )
    normalized = run_grid.normalize_probabilities(raw, 3)
    assert normalized.dtype == np.float64
    assert np.allclose(normalized.sum(axis=1), 1.0, rtol=0.0, atol=1e-15)
    run_grid.validate_oof(normalized, 2, 3)


def test_fold_local_oversampling_and_row_placebo_are_deterministic():
    frame = pd.DataFrame(
        {
            "original_id": ["a0", "a1", "a2", "b0"],
            "text": ["alpha zero", "alpha one", "alpha two", "beta zero"],
            "label": ["A", "A", "A", "B"],
            "source": ["original"] * 4,
            "parent_ids": ["a0", "a1", "a2", "b0"],
        }
    )
    first = run_grid.oversample_training_rows(
        frame, 1.0, np.random.default_rng(123)
    )
    second = run_grid.oversample_training_rows(
        frame, 1.0, np.random.default_rng(123)
    )
    pd.testing.assert_frame_equal(first, second)
    assert first["label"].value_counts().to_dict() == {"A": 3, "B": 3}
    synthetic = first[first["source"] == "synthetic"]
    assert len(synthetic) == 2
    assert set(synthetic["parent_ids"]) == {"b0"}
    run_grid.validate_training_ancestry(first, {"a0", "a1", "a2", "b0"}, {"v0"})

    order = np.random.default_rng(77).permutation(len(frame))
    placebo = frame.iloc[order].reset_index(drop=True)
    assert sorted(placebo["original_id"]) == sorted(frame["original_id"])
    assert placebo["original_id"].tolist() != frame["original_id"].tolist()


def test_binary_cell_records_logloss_and_roc_auc(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "binary_data"
    data_dir.mkdir()
    train = pd.DataFrame(
        {
            "id": [f"row-{index}" for index in range(20)],
            "comment": [f"binary class text sample {index}" for index in range(20)],
            "insult": [index % 2 for index in range(20)],
        }
    )
    test = pd.DataFrame({"comment": ["unlabeled test text"]})
    train.to_csv(data_dir / "train.csv", index=False)
    test.to_csv(data_dir / "test.csv", index=False)
    spec = {
        "task": "binary_tiny",
        "data_dir": str(data_dir),
        "metric": "binary_logloss_roc_auc",
        "n_folds": 5,
        "seeds": [0],
        "fold_seed": 42,
        "data_seed": 20260710,
        "text_column": "comment",
        "label_column": "insult",
        "id_column": "id",
        "class_order": ["0", "1"],
        "val_hash_file": str(tmp_path / "out" / "binary_val.sha256"),
        "rows": {"anchor": {"kind": "fake", "params": {}}},
        "columns": {"D0_baseline": {"op": "none"}},
    }
    canonical, _, hashes = run_grid.load_sources(spec)
    manifest, classes, fold_hash = run_grid.build_fold_manifest(
        canonical, spec, hashes["train"]
    )

    class UniformBinaryModel:
        classes_ = np.asarray([0, 1])

        def fit(self, _texts, _labels):
            return self

        def predict_proba(self, texts):
            return np.full((len(texts), 2), 0.5)

    monkeypatch.setattr(
        run_grid, "build_model", lambda *_args, **_kwargs: UniformBinaryModel()
    )
    spec_hash = run_grid.stable_json_hash(spec)
    result = run_grid.run_cell(
        canonical,
        manifest,
        classes,
        fold_hash,
        hashes,
        spec,
        spec_hash,
        "anchor",
        "D0_baseline",
        0,
        1,
        None,
    )
    assert result["cv_logloss"] == pytest.approx(np.log(2.0))
    assert result["cv_roc_auc"] == pytest.approx(0.5)

    y = canonical["label"].map({"0": 0, "1": 1}).to_numpy()
    run_grid.validate_saved_cell(
        run_grid.cell_paths("binary_tiny", "anchor", "D0_baseline", 0),
        len(canonical),
        classes,
        run_grid.stable_json_hash(canonical["original_id"].tolist()),
        fold_hash,
        spec_hash,
        y,
    )
