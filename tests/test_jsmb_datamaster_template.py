from __future__ import annotations

import json
import dataclasses
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.jsmb_aopen import TaskContext, compile_candidate, run_mock_planning
from src.jsmb_datamaster_template import (
    DataMasterTemplateError,
    render_datamaster_algorithm,
    sha256_text,
)


def compiled_spooky():
    task = TaskContext(
        task_id="spooky-author-identification",
        modality_family="text_classification",
        target_kind="classification",
        metric="multiclass_log_loss",
        metric_direction="minimize",
    )
    return compile_candidate(run_mock_planning(task, 0), "anchor", tuning_rung=0)


TASK_SPECS = {
    "aerial-cactus-identification": (
        "image_feature_classification",
        "classification",
        "roc_auc",
        "maximize",
        ["id", "has_cactus"],
        "anchor",
    ),
    "denoising-dirty-documents": (
        "image_denoising",
        "regression",
        "rmse",
        "minimize",
        ["id", "value"],
        "anchor",
    ),
    "jigsaw-toxic-comment-classification-challenge": (
        "text_classification",
        "classification",
        "mean_columnwise_roc_auc",
        "maximize",
        [
            "id",
            "toxic",
            "severe_toxic",
            "obscene",
            "threat",
            "insult",
            "identity_hate",
        ],
        "anchor",
    ),
    "leaf-classification": (
        "tabular",
        "classification",
        "multiclass_log_loss",
        "minimize",
        ["id", "class_a", "class_b", "class_c"],
        "anchor",
    ),
    "nomad2018-predict-transparent-conductors": (
        "tabular",
        "regression",
        "mean_columnwise_rmsle",
        "minimize",
        ["id", "formation_energy_ev_natom", "bandgap_energy_ev"],
        "anchor",
    ),
    "text-normalization-challenge-english-language": (
        "token_normalization",
        "sequence",
        "token_accuracy",
        "maximize",
        ["id", "after"],
        "c2",
    ),
    "text-normalization-challenge-russian-language": (
        "token_normalization",
        "sequence",
        "token_accuracy",
        "maximize",
        ["id", "after"],
        "c2",
    ),
}


def compiled_task(task_id: str):
    family, target, metric, direction, _columns, candidate_id = TASK_SPECS[task_id]
    task = TaskContext(task_id, family, target, metric, direction)
    return compile_candidate(
        run_mock_planning(task, 0), candidate_id, tuning_rung=0
    )


def rendered_task(task_id: str):
    return render_datamaster_algorithm(
        task_id=task_id,
        agent_seed=0,
        compiled=compiled_task(task_id),
        submission_contract={"columns": TASK_SPECS[task_id][4]},
        threads=1,
    )


BASE_PREFIX = '''
class BaseDataLoader:
    def get_data(self):
        self.setup()
        return self.train_data, self.test_data
'''


def execute_assembled(tmp_path: Path, monkeypatch, algorithm, loader_source: str):
    namespace = {"__name__": "assembled_test", "np": np, "pd": pd, "Counter": Counter}
    monkeypatch.chdir(tmp_path)
    exec(
        compile(BASE_PREFIX + "\n" + loader_source + "\n" + algorithm.source, "assembled.py", "exec"),
        namespace,
    )
    namespace["main"]()
    submission = pd.read_csv(tmp_path / "submission" / "submission.csv")
    record = json.loads(
        (tmp_path / "working" / "jsmb_public_validation.json").read_text(
            encoding="utf-8"
        )
    )
    oof = np.load(tmp_path / "working" / "jsmb_oof.npy", allow_pickle=False)
    return submission, record, oof


def test_wrapper_is_stable_hash_bound_and_crosses_released_loader():
    first = render_datamaster_algorithm(
        task_id="spooky-author-identification",
        agent_seed=0,
        compiled=compiled_spooky(),
        submission_contract={"columns": ["id", "EAP", "HPL", "MWS"]},
    )
    second = render_datamaster_algorithm(
        task_id="spooky-author-identification",
        agent_seed=0,
        compiled=compiled_spooky(),
        submission_contract={"columns": ["id", "EAP", "HPL", "MWS"]},
    )
    assert first == second
    assert first.source_sha256 == sha256_text(first.source)
    assert "MyDataLoader()" in first.source
    assert "get_data()" in first.source
    assert "from __future__" not in first.source


def test_assembled_spooky_wrapper_trains_and_emits_valid_public_artifacts(
    tmp_path: Path, monkeypatch
):
    algorithm = render_datamaster_algorithm(
        task_id="spooky-author-identification",
        agent_seed=0,
        compiled=compiled_spooky(),
        submission_contract={"columns": ["id", "EAP", "HPL", "MWS"]},
        threads=1,
    )
    prefix = '''
class BaseDataLoader:
    def get_data(self):
        self.setup()
        return self.train_data, self.test_data

class MyDataLoader(BaseDataLoader):
    def setup(self):
        texts = []
        labels = []
        for index in range(12):
            for label, word in enumerate(("raven", "cthulhu", "frankenstein")):
                texts.append(word + " token " + str(index))
                labels.append(label)
        self.train_data = {
            "X_train": np.asarray(texts[:24], dtype=object),
            "y_train": np.asarray(labels[:24]),
            "X_val": np.asarray(texts[24:30], dtype=object),
            "y_val": np.asarray(labels[24:30]),
            "X_holdout": np.asarray(texts[30:], dtype=object),
            "y_holdout": np.asarray(labels[30:]),
            "num_labels": 3,
        }
        self.test_data = {
            "X_test": np.asarray(["raven", "cthulhu", "frankenstein"], dtype=object),
            "test_ids": np.asarray(["te1", "te2", "te3"]),
        }
'''
    namespace = {"__name__": "assembled_test", "np": np}
    monkeypatch.chdir(tmp_path)
    exec(compile(prefix + "\n" + algorithm.source, "assembled.py", "exec"), namespace)
    namespace["main"]()

    submission = pd.read_csv(tmp_path / "submission" / "submission.csv")
    assert submission.columns.tolist() == ["id", "EAP", "HPL", "MWS"]
    assert np.allclose(submission[["EAP", "HPL", "MWS"]].sum(axis=1), 1.0)
    record = json.loads(
        (tmp_path / "working" / "jsmb_public_validation.json").read_text(
            encoding="utf-8"
        )
    )
    assert record["private_score_accessed"] is False
    assert np.isfinite(record["metric_value"])
    assert (tmp_path / "working" / "jsmb_oof.npy").is_file()


def test_wrapper_rejects_wrong_contract_and_incompatible_plugin():
    compiled = compiled_spooky()
    with pytest.raises(DataMasterTemplateError, match="columns drifted"):
        render_datamaster_algorithm(
            task_id="spooky-author-identification",
            agent_seed=0,
            compiled=compiled,
            submission_contract={"columns": ["id", "bad"]},
        )
    with pytest.raises(DataMasterTemplateError, match="incompatible"):
        render_datamaster_algorithm(
            task_id="leaf-classification",
            agent_seed=0,
            compiled=compiled,
            submission_contract={"columns": ["id", "A", "B", "C"]},
        )
    for invalid_threads in (True, 1.5, 0, 9):
        with pytest.raises(DataMasterTemplateError, match="thread count"):
            render_datamaster_algorithm(
                task_id="spooky-author-identification",
                agent_seed=0,
                compiled=compiled,
                submission_contract={"columns": ["id", "EAP", "HPL", "MWS"]},
                threads=invalid_threads,
            )
    with pytest.raises(DataMasterTemplateError, match="begin with id"):
        render_datamaster_algorithm(
            task_id="spooky-author-identification",
            agent_seed=0,
            compiled=compiled,
            submission_contract={"columns": ["id", 7, "HPL", "MWS"]},
        )
    rendered = render_datamaster_algorithm(
        task_id="spooky-author-identification",
        agent_seed=0,
        compiled=compiled,
        submission_contract={"columns": ["id", "EAP", "HPL", "MWS"]},
    )
    with pytest.raises(DataMasterTemplateError, match="loader contract"):
        dataclasses.replace(rendered, loader_contract="compatible-clone").validate()


def test_all_remaining_wrappers_are_byte_stable_and_cross_released_loader_boundary():
    for task_id in TASK_SPECS:
        first = rendered_task(task_id)
        second = rendered_task(task_id)
        assert first == second
        assert first.source_sha256 == sha256_text(first.source)
        assert first.loader_contract == "released.MyDataLoader.get_data.v1"
        assert "MyDataLoader()" in first.source
        assert "get_data()" in first.source
        assert "read_csv(" not in first.source
        assert "Image.open(" not in first.source
        assert "os.listdir(" not in first.source
        assert "from __future__" not in first.source


def test_assembled_aerial_wrapper_consumes_image_loader_tensors(
    tmp_path: Path, monkeypatch
):
    loader = r'''
class MyDataLoader(BaseDataLoader):
    def setup(self):
        train_images = np.asarray([
            np.zeros((3, 2, 2)), np.ones((3, 2, 2)),
            np.zeros((3, 2, 2)) + 0.1, np.ones((3, 2, 2)) * 0.9,
            np.zeros((3, 2, 2)) + 0.2, np.ones((3, 2, 2)) * 0.8,
        ])
        train_labels = np.asarray([0, 1, 0, 1, 0, 1])
        val_images = np.asarray([
            np.zeros((3, 2, 2)) + 0.15, np.ones((3, 2, 2)) * 0.85,
            np.zeros((3, 2, 2)) + 0.25, np.ones((3, 2, 2)) * 0.75,
        ])
        val_labels = np.asarray([0, 1, 0, 1])
        test_images = np.asarray([
            np.zeros((3, 2, 2)) + 0.3, np.ones((3, 2, 2)) * 0.7,
        ])
        ids = np.asarray(["c1.jpg", "c2.jpg"])
        self.train_data = {
            "train_loader": [(train_images, train_labels)],
            "val_loader": [(val_images, val_labels)],
            "train_df": None,
            "val_df": None,
        }
        self.test_data = {
            "test_loaders": {
                "orig": [(test_images, ids)],
                "hflip": [(test_images, ids)],
                "vflip": [(test_images, ids)],
            },
            "test_ids": ids.tolist(),
        }
'''
    submission, record, oof = execute_assembled(
        tmp_path, monkeypatch, rendered_task("aerial-cactus-identification"), loader
    )
    assert submission.columns.tolist() == ["id", "has_cactus"]
    assert submission["id"].tolist() == ["c1.jpg", "c2.jpg"]
    assert submission["has_cactus"].between(0, 1).all()
    assert oof.shape == (4,)
    assert record["metric_name"] == "roc_auc"
    assert record["metric_direction"] == "maximize"
    assert record["private_score_accessed"] is False


def test_assembled_denoising_wrapper_emits_exact_pixel_rows(
    tmp_path: Path, monkeypatch
):
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    (test_dir / "10.png").write_bytes(b"public-test-capability")
    loader = r'''
_TEST_IMAGES = {"10.png": np.asarray([[0.2, 0.4], [0.6, 0.8]])}

def load_grayscale(path):
    return _TEST_IMAGES[os.path.basename(path)].copy()

class MyDataLoader(BaseDataLoader):
    def __init__(self):
        self.test_dir = "test"

    def setup(self):
        dirty_a = np.asarray([[0.0, 0.2], [0.8, 1.0]])
        clean_a = np.asarray([[0.0, 0.1], [0.9, 1.0]])
        dirty_b = np.asarray([[0.1, 0.3], [0.7, 0.9]])
        clean_b = np.asarray([[0.0, 0.2], [0.8, 1.0]])
        self.train_data = [(dirty_a, clean_a, "train1"), (dirty_b, clean_b, "train2")]
        self.test_data = [(dirty_b, clean_b, "7")]
'''
    submission, record, oof = execute_assembled(
        tmp_path, monkeypatch, rendered_task("denoising-dirty-documents"), loader
    )
    assert submission.columns.tolist() == ["id", "value"]
    assert submission["id"].tolist() == ["10_1_1", "10_1_2", "10_2_1", "10_2_2"]
    assert len(oof) == 4
    assert record["metric_name"] == "rmse"
    assert np.isfinite(record["metric_value"])


def test_assembled_jigsaw_wrapper_fits_each_label_independently(
    tmp_path: Path, monkeypatch
):
    labels = TASK_SPECS["jigsaw-toxic-comment-classification-challenge"][4][1:]
    rows = []
    for index in range(24):
        row = {
            "id": "tr" + str(index),
            "comment_text": ("calm " if index % 2 == 0 else "toxic ") + str(index),
            "fold": 0 if index < 8 else 1,
            "is_external_val": index < 8,
        }
        for label_index, label in enumerate(labels):
            row[label] = (index + label_index) % 2
        rows.append(row)
    train_json = json.dumps(rows)
    loader = f'''
class MyDataLoader(BaseDataLoader):
    def setup(self):
        labels = {labels!r}
        train_frame = pd.DataFrame(json.loads({train_json!r}))
        test_frame = pd.DataFrame({{"id": ["te1", "te2"], "comment_text": ["calm", "toxic"]}})
        self.train_data = {{
            "train_df": train_frame,
            "tokenizer": object(),
            "label_cols": labels,
            "max_len": 192,
            "n_folds": 5,
            "has_val_csv": True,
        }}
        self.test_data = {{
            "test_df": test_frame,
            "tokenizer": object(),
            "label_cols": labels,
            "max_len": 192,
        }}
'''
    submission, record, oof = execute_assembled(
        tmp_path,
        monkeypatch,
        rendered_task("jigsaw-toxic-comment-classification-challenge"),
        loader,
    )
    assert submission.columns.tolist() == TASK_SPECS[
        "jigsaw-toxic-comment-classification-challenge"
    ][4]
    assert submission.shape == (2, 7)
    assert submission.iloc[:, 1:].apply(lambda column: column.between(0, 1).all()).all()
    assert oof.shape == (8, 6)
    assert record["metric_name"] == "mean_columnwise_roc_auc"


def test_assembled_leaf_wrapper_uses_dynamic_sample_species_order(
    tmp_path: Path, monkeypatch
):
    loader = r'''
class MyDataLoader(BaseDataLoader):
    def setup(self):
        X_train = np.asarray([
            [0.0, 0.0], [0.1, 0.0], [0.0, 0.1],
            [1.0, 1.0], [0.9, 1.0], [1.0, 0.9],
            [2.0, 2.0], [1.9, 2.0], [2.0, 1.9],
        ])
        y_train = np.asarray([0, 0, 0, 1, 1, 1, 2, 2, 2])
        X_val = np.asarray([[0.05, 0.05], [0.95, 0.95], [1.95, 1.95]])
        y_val = np.asarray([0, 1, 2])
        names = np.asarray(["class_a", "class_b", "class_c"])
        self.train_data = {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "class_weights": np.ones(3),
            "num_classes": 3,
            "class_names": names,
        }
        self.test_data = {
            "X_test": np.asarray([[0.2, 0.2], [1.8, 1.8]]),
            "test_ids": np.asarray([101, 102]),
            "class_names": names,
        }
'''
    submission, record, oof = execute_assembled(
        tmp_path, monkeypatch, rendered_task("leaf-classification"), loader
    )
    assert submission.columns.tolist() == ["id", "class_a", "class_b", "class_c"]
    assert np.allclose(submission.iloc[:, 1:].sum(axis=1), 1.0)
    assert oof.shape == (3, 3)
    assert record["metric_name"] == "multiclass_log_loss"


def test_assembled_nomad_wrapper_fits_two_regression_targets_independently(
    tmp_path: Path, monkeypatch
):
    loader = r'''
class MyDataLoader(BaseDataLoader):
    def setup(self):
        X_full = np.asarray([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
        y1 = np.log1p(np.asarray([0.1, 0.2, 0.4, 0.8, 1.6, 3.2]))
        y2 = np.log1p(np.asarray([0.2, 0.3, 0.5, 0.9, 1.7, 3.3]))
        self.train_data = {
            "X_train": X_full[:4],
            "X_val": X_full[4:],
            "y1_train": y1[:4],
            "y1_val": y1[4:],
            "y2_train": y2[:4],
            "y2_val": y2[4:],
            "cat_features": [],
            "feature_cols": ["x"],
            "X_full": X_full,
            "y1_full": y1,
            "y2_full": y2,
        }
        self.test_data = {
            "X_test": np.asarray([[1.5], [4.5]]),
            "test_ids": np.asarray([11, 12]),
        }
'''
    submission, record, oof = execute_assembled(
        tmp_path,
        monkeypatch,
        rendered_task("nomad2018-predict-transparent-conductors"),
        loader,
    )
    assert submission.columns.tolist() == TASK_SPECS[
        "nomad2018-predict-transparent-conductors"
    ][4]
    assert (submission.iloc[:, 1:] >= 0).all().all()
    assert oof.shape == (2, 2)
    assert record["metric_name"] == "mean_columnwise_rmsle"


def test_assembled_english_normalization_wrapper_uses_released_maps(
    tmp_path: Path, monkeypatch
):
    loader = r'''
class MyDataLoader(BaseDataLoader):
    def setup(self):
        validation = pd.DataFrame({
            "sentence_id": [10, 10],
            "token_id": [0, 1],
            "before": ["NYC", "USA"],
            "after": ["New York", "United States"],
        })
        self.train_data = {
            "total_counts": {"NYC": 3, "USA": 2},
            "rb_correct_counts": {},
            "bad_befores": {"NYC", "USA"},
            "mem_counts": {
                "NYC": Counter({"New York": 3, "N.Y.C.": 1}),
                "USA": Counter({"United States": 2}),
            },
            "left_counts": {},
            "right_counts": {},
            "tri_counts": {},
            "val_df": validation,
            "norm_cache": {},
        }
        self.test_data = pd.DataFrame({
            "sentence_id": [20, 20],
            "token_id": [0, 1],
            "before": ["NYC", "USA"],
        })
'''
    submission, record, oof = execute_assembled(
        tmp_path,
        monkeypatch,
        rendered_task("text-normalization-challenge-english-language"),
        loader,
    )
    assert submission.columns.tolist() == ["id", "after"]
    assert submission["id"].tolist() == ["20_0", "20_1"]
    assert submission["after"].tolist() == ["New York", "United States"]
    assert oof.tolist() == ["New York", "United States"]
    assert record["metric_value"] == 1.0


def test_assembled_russian_normalization_wrapper_reconstructs_seq2seq_maps(
    tmp_path: Path, monkeypatch
):
    loader = r'''
class MyDataLoader(BaseDataLoader):
    def setup(self):
        X_word = np.asarray([
            [0, 1, 0], [0, 2, 0], [0, 1, 0], [0, 2, 0],
            [0, 1, 0], [0, 2, 0], [0, 1, 0], [0, 2, 0],
        ], dtype=np.int32)
        zeros = np.zeros_like(X_word)
        self.train_data = {
            "X_word": X_word,
            "X_suffix": zeros.astype(np.int16),
            "X_prefix": zeros.astype(np.int16),
            "X_case": zeros.astype(np.int8),
            "X_uidx": zeros.astype(np.int32),
            "y_norm": np.zeros(8, dtype=np.int64),
            "y_class": np.zeros(8, dtype=np.int64),
            "sentence_ids": np.arange(1, 9),
            "val_sentence_ids": {7, 8},
            "vocab_size": 10,
            "suffix_vocab_size": 10,
            "prefix_vocab_size": 10,
            "max_variants": 2,
            "window_size": 1,
            "max_char_len": 5,
            "num_classes": 1,
            "char_vocab_size": 3,
            "char_matrix": np.zeros((3, 5), dtype=np.int16),
        }
        test_ambig = pd.DataFrame({
            "sentence_id": [30, 30],
            "token_id": [0, 1],
            "before": ["foo", "bar"],
        }, index=[0, 1])
        test_nonambig = pd.DataFrame({
            "sentence_id": [30], "token_id": [2], "before": ["baz"]
        }, index=[2])
        self.test_data = {
            "test_ambig": test_ambig,
            "test_nonambig": test_nonambig,
            "test_word_seq": np.asarray([[0, 1, 0], [0, 2, 0]], dtype=np.int32),
            "test_suffix_seq": np.zeros((2, 3), dtype=np.int16),
            "test_prefix_seq": np.zeros((2, 3), dtype=np.int16),
            "test_case_seq": np.zeros((2, 3), dtype=np.int8),
            "test_uidx_seq": np.zeros((2, 3), dtype=np.int32),
            "word_cols": ["L1_w_idx", "C_w_idx", "R1_w_idx"],
            "token_map": {"foo": ["FOO"], "bar": ["BAR"]},
            "default_after_map": {"foo": "FOO", "bar": "BAR", "baz": "baz"},
        }
'''
    submission, record, oof = execute_assembled(
        tmp_path,
        monkeypatch,
        rendered_task("text-normalization-challenge-russian-language"),
        loader,
    )
    assert submission.columns.tolist() == ["id", "after"]
    assert submission["id"].tolist() == ["30_0", "30_1", "30_2"]
    assert submission["after"].tolist() == ["FOO", "BAR", "baz"]
    assert oof.tolist() == ["FOO", "BAR"]
    assert record["metric_name"] == "token_accuracy"
    assert record["metric_value"] == 1.0


def test_new_wrapper_fails_closed_when_released_loader_schema_drifts(
    tmp_path: Path, monkeypatch
):
    loader = r'''
class MyDataLoader(BaseDataLoader):
    def setup(self):
        self.train_data = {
            "train_loader": [], "val_loader": [], "train_df": None, "val_df": None,
            "unexpected": True,
        }
        self.test_data = {"test_loaders": {}, "test_ids": []}
'''
    algorithm = rendered_task("aerial-cactus-identification")
    namespace = {"__name__": "assembled_test", "np": np, "pd": pd}
    monkeypatch.chdir(tmp_path)
    exec(
        compile(BASE_PREFIX + "\n" + loader + "\n" + algorithm.source, "drift.py", "exec"),
        namespace,
    )
    with pytest.raises(ValueError, match="contract drifted"):
        namespace["main"]()


def test_new_wrappers_reject_sample_schema_drift():
    with pytest.raises(DataMasterTemplateError, match="submission columns drifted"):
        render_datamaster_algorithm(
            task_id="aerial-cactus-identification",
            agent_seed=0,
            compiled=compiled_task("aerial-cactus-identification"),
            submission_contract={"columns": ["id", "wrong"]},
        )
    with pytest.raises(DataMasterTemplateError, match="species columns"):
        render_datamaster_algorithm(
            task_id="leaf-classification",
            agent_seed=0,
            compiled=compiled_task("leaf-classification"),
            submission_contract={"columns": ["id", "only_one_class"]},
        )
