#!/usr/bin/env python3
"""Deterministic A-open algorithm templates for the released DataMaster boundary.

DataMaster assembles ``BaseDataLoader + MyDataLoader + algorithm template`` into
one file.  A-open compiler plugins are therefore wrapped without a misplaced
``__future__`` import and the generated algorithm calls ``MyDataLoader.get_data``
directly.  Sarvam never writes this wrapper.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

from .jsmb_aopen import CompiledCandidate, audit_generated_source, canonical_json


class DataMasterTemplateError(RuntimeError):
    """A compiled candidate cannot satisfy the released loader contract."""


_FUTURE_LINE = re.compile(r"(?m)^from __future__ import annotations\s*\n")


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _strip_future_import(source: str) -> str:
    cleaned, count = _FUTURE_LINE.subn("", source, count=1)
    if count != 1:
        raise DataMasterTemplateError("compiled plugin lacks its frozen future import")
    return cleaned.lstrip("\n")


@dataclass(frozen=True)
class DataMasterAlgorithm:
    task_id: str
    agent_seed: int
    candidate_id: str
    preset: str
    source: str
    source_sha256: str
    plugin_sha256: str
    loader_contract: str

    def validate(self) -> None:
        if self.task_id not in _TASK_PRESETS:
            raise DataMasterTemplateError("algorithm task is outside locked JSMB-8")
        if self.agent_seed not in {0, 1, 2}:
            raise DataMasterTemplateError("agent seed is outside the frozen frame")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,159}", self.candidate_id):
            raise DataMasterTemplateError("candidate ID is invalid")
        if self.preset not in _TASK_PRESETS[self.task_id]:
            raise DataMasterTemplateError("algorithm preset is incompatible with its task")
        if self.loader_contract != "released.MyDataLoader.get_data.v1":
            raise DataMasterTemplateError("released loader contract identifier drifted")
        if sha256_text(self.source) != self.source_sha256:
            raise DataMasterTemplateError("algorithm template hash mismatch")
        if not re.fullmatch(r"[0-9a-f]{64}", self.plugin_sha256):
            raise DataMasterTemplateError("plugin hash is invalid")
        try:
            tree = ast.parse(self.source)
        except SyntaxError as exc:
            raise DataMasterTemplateError("algorithm template is invalid Python") from exc
        if any(isinstance(node, (ast.AsyncFunctionDef, ast.Await)) for node in ast.walk(tree)):
            raise DataMasterTemplateError("algorithm template may not be asynchronous")
        if "MyDataLoader()" not in self.source or "get_data()" not in self.source:
            raise DataMasterTemplateError("algorithm does not cross MyDataLoader.get_data")
        if "from __future__" in self.source:
            raise DataMasterTemplateError("assembled template may not contain future imports")


_SPOOKY_WRAPPER = r'''
import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

JSMB_TASK_ID = {task_id!r}
JSMB_AGENT_SEED = {agent_seed}
JSMB_THREADS = {threads}
JSMB_TARGET_COLUMNS = {target_columns!r}
JSMB_PLUGIN_SHA256 = {plugin_sha256!r}


def _jsmb_probabilities(model, inputs):
    values = np.asarray(predict_model(model, inputs), dtype=float)
    if values.ndim != 2 or values.shape[1] != len(JSMB_TARGET_COLUMNS):
        raise ValueError("compiled model returned the wrong probability shape")
    if not np.isfinite(values).all():
        raise ValueError("compiled model returned non-finite probabilities")
    values = np.clip(values, 1e-12, 1.0)
    row_sums = values.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("compiled model returned zero probability mass")
    return values / row_sums


def main():
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    loader = MyDataLoader()
    train_data, test_data = loader.get_data()
    required_train = {{"X_train", "y_train", "X_val", "y_val", "X_holdout", "y_holdout", "num_labels"}}
    required_test = {{"X_test", "test_ids"}}
    if required_train.difference(train_data) or required_test.difference(test_data):
        raise ValueError("released Spooky MyDataLoader contract drifted")
    if int(train_data["num_labels"]) != len(JSMB_TARGET_COLUMNS):
        raise ValueError("released label count differs from the public submission contract")

    validation_model = fit_model(
        train_data["X_train"],
        train_data["y_train"],
        seed=JSMB_AGENT_SEED,
        threads=JSMB_THREADS,
    )
    validation_predictions = _jsmb_probabilities(validation_model, train_data["X_val"])
    validation_metric = float(
        log_loss(
            np.asarray(train_data["y_val"], dtype=int),
            validation_predictions,
            labels=np.arange(len(JSMB_TARGET_COLUMNS)),
        )
    )

    full_inputs = np.concatenate(
        [train_data["X_train"], train_data["X_val"], train_data["X_holdout"]]
    )
    full_targets = np.concatenate(
        [train_data["y_train"], train_data["y_val"], train_data["y_holdout"]]
    )
    final_model = fit_model(
        full_inputs,
        full_targets,
        seed=JSMB_AGENT_SEED,
        threads=JSMB_THREADS,
    )
    test_predictions = _jsmb_probabilities(final_model, test_data["X_test"])
    identifiers = np.asarray(test_data["test_ids"]).astype(str)
    if len(identifiers) != len(test_predictions):
        raise ValueError("test IDs and predictions have different lengths")

    os.makedirs("submission", exist_ok=True)
    os.makedirs("working", exist_ok=True)
    frame = pd.DataFrame(test_predictions, columns=list(JSMB_TARGET_COLUMNS))
    frame.insert(0, "id", identifiers)
    frame.to_csv("submission/submission.csv", index=False)
    np.save("working/jsmb_oof.npy", validation_predictions, allow_pickle=False)
    record = {{
        "schema_version": 1,
        "task_id": JSMB_TASK_ID,
        "agent_seed": JSMB_AGENT_SEED,
        "metric_name": "multiclass_log_loss",
        "metric_direction": "minimize",
        "metric_value": validation_metric,
        "plugin_sha256": JSMB_PLUGIN_SHA256,
        "private_score_accessed": False,
        "process_cpu_s": time.process_time() - started_cpu,
        "wall_s": time.monotonic() - started_wall,
    }}
    with open("working/jsmb_public_validation.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, sort_keys=True, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
    print("JSMB_PUBLIC_VALIDATION=" + json.dumps(record, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
'''


_COMMON_RUNTIME = r'''
import json
import os
import time
import numpy as np
import pandas as pd

JSMB_TASK_ID = __TASK_ID__
JSMB_AGENT_SEED = __AGENT_SEED__
JSMB_THREADS = __THREADS__
JSMB_TARGET_COLUMNS = __TARGET_COLUMNS__
JSMB_PLUGIN_SHA256 = __PLUGIN_SHA256__


def _jsmb_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _jsmb_finish(frame, oof, metric_name, metric_direction, metric_value, started_wall, started_cpu):
    if tuple(frame.columns) != tuple(JSMB_TARGET_COLUMNS):
        raise ValueError("submission columns differ from the frozen sample schema")
    if len(frame) == 0:
        raise ValueError("submission must contain at least one row")
    identifiers = frame.iloc[:, 0].astype(str)
    if identifiers.eq("").any() or identifiers.duplicated().any() or identifiers.str.contains("\x00", regex=False).any():
        raise ValueError("submission identifiers are empty, duplicated, or invalid")
    targets = frame.iloc[:, 1:]
    if targets.shape[1] == 0:
        raise ValueError("submission must contain at least one target column")
    if JSMB_TASK_ID.endswith("-language"):
        text = targets.astype(str)
        if text.eq("").any().any() or text.apply(lambda column: column.str.contains(r"[\x00-\x1f]", regex=True).any()).any():
            raise ValueError("normalization submission contains invalid text")
    else:
        numeric_targets = targets.to_numpy(dtype=float)
        if not np.isfinite(numeric_targets).all():
            raise ValueError("submission contains non-finite numeric targets")
    oof_array = np.asarray(oof)
    if oof_array.size == 0:
        raise ValueError("public OOF predictions are empty")
    if oof_array.dtype.kind in "biufc" and not np.isfinite(oof_array.astype(float)).all():
        raise ValueError("public OOF predictions are non-finite")
    if oof_array.dtype.kind not in "biufc" and any(not str(value) or "\x00" in str(value) for value in oof_array.reshape(-1)):
        raise ValueError("public OOF predictions contain invalid text")
    metric_value = float(metric_value)
    if not np.isfinite(metric_value):
        raise ValueError("public validation metric is non-finite")
    os.makedirs("submission", exist_ok=True)
    os.makedirs("working", exist_ok=True)
    frame.to_csv("submission/submission.csv", index=False)
    np.save("working/jsmb_oof.npy", oof_array, allow_pickle=False)
    record = {
        "schema_version": 1,
        "task_id": JSMB_TASK_ID,
        "agent_seed": JSMB_AGENT_SEED,
        "metric_name": metric_name,
        "metric_direction": metric_direction,
        "metric_value": metric_value,
        "plugin_sha256": JSMB_PLUGIN_SHA256,
        "private_score_accessed": False,
        "process_cpu_s": time.process_time() - started_cpu,
        "wall_s": time.monotonic() - started_wall,
    }
    with open("working/jsmb_public_validation.json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, sort_keys=True, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
    print("JSMB_PUBLIC_VALIDATION=" + json.dumps(record, sort_keys=True, separators=(",", ":")))
'''


_AERIAL_BODY = r'''
from sklearn.metrics import roc_auc_score


def _jsmb_image_array(batch):
    values = _jsmb_numpy(batch).astype(float, copy=False)
    if values.ndim != 4:
        raise ValueError("released image loader must emit rank-four batches")
    if values.shape[1] in (1, 3, 4):
        values = np.transpose(values, (0, 2, 3, 1))
    if not np.isfinite(values).all():
        raise ValueError("released image loader emitted non-finite tensors")
    return values


def _jsmb_labeled_batches(loader):
    images = []
    labels = []
    for batch in loader:
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError("released labeled image batch contract drifted")
        image_batch, label_batch = batch
        images.append(_jsmb_image_array(image_batch))
        labels.append(_jsmb_numpy(label_batch).reshape(-1))
    if not images:
        raise ValueError("released image loader emitted no labeled batches")
    X = np.concatenate(images, axis=0)
    y = np.concatenate(labels, axis=0).astype(int)
    if len(X) != len(y) or set(np.unique(y)).difference({0, 1}):
        raise ValueError("released binary image labels drifted")
    return X, y


def _jsmb_test_batches(loader):
    images = []
    identifiers = []
    for batch in loader:
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError("released test image batch contract drifted")
        image_batch, id_batch = batch
        images.append(_jsmb_image_array(image_batch))
        identifiers.extend([str(value) for value in list(id_batch)])
    if not images:
        raise ValueError("released image loader emitted no test batches")
    values = np.concatenate(images, axis=0)
    if len(values) != len(identifiers):
        raise ValueError("test image tensors and IDs differ in length")
    return values, identifiers


def _jsmb_binary_probability(model, values):
    predicted = np.asarray(predict_model(model, values), dtype=float)
    if predicted.ndim != 2 or predicted.shape[1] != 2:
        raise ValueError("compiled binary image plugin returned the wrong shape")
    probabilities = predicted[:, 1]
    if not np.isfinite(probabilities).all():
        raise ValueError("compiled binary image plugin returned non-finite values")
    return np.clip(probabilities, 0.0, 1.0)


def main():
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    train_data, test_data = MyDataLoader().get_data()
    if set(train_data) != {"train_loader", "val_loader", "train_df", "val_df"}:
        raise ValueError("released aerial-cactus train loader contract drifted")
    if set(test_data) != {"test_loaders", "test_ids"}:
        raise ValueError("released aerial-cactus test loader contract drifted")
    if set(test_data["test_loaders"]) != {"orig", "hflip", "vflip"}:
        raise ValueError("released aerial-cactus TTA contract drifted")
    X_train, y_train = _jsmb_labeled_batches(train_data["train_loader"])
    X_val, y_val = _jsmb_labeled_batches(train_data["val_loader"])
    if len(np.unique(y_val)) != 2:
        raise ValueError("public aerial-cactus validation split lacks both classes")
    validation_model = fit_model(
        X_train, y_train, seed=JSMB_AGENT_SEED, threads=JSMB_THREADS
    )
    oof = _jsmb_binary_probability(validation_model, X_val)
    metric = float(roc_auc_score(y_val, oof))
    final_model = fit_model(
        np.concatenate([X_train, X_val], axis=0),
        np.concatenate([y_train, y_val], axis=0),
        seed=JSMB_AGENT_SEED,
        threads=JSMB_THREADS,
    )
    expected_ids = [str(value) for value in list(test_data["test_ids"])]
    tta_predictions = []
    for name in ("orig", "hflip", "vflip"):
        X_test, observed_ids = _jsmb_test_batches(test_data["test_loaders"][name])
        if observed_ids != expected_ids:
            raise ValueError("released TTA loader changed test ID order")
        tta_predictions.append(_jsmb_binary_probability(final_model, X_test))
    test_predictions = np.mean(np.vstack(tta_predictions), axis=0)
    frame = pd.DataFrame({"id": expected_ids, "has_cactus": test_predictions})
    _jsmb_finish(frame, oof, "roc_auc", "maximize", metric, started_wall, started_cpu)


if __name__ == "__main__":
    main()
'''


_DENOISING_BODY = r'''
def _jsmb_image_rows(value, label):
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("released denoising loader emitted an invalid grayscale image")
    return array


def _jsmb_denoise_one(model, image):
    predicted = np.asarray(predict_model(model, [image]), dtype=float)
    if predicted.shape != (1,) + image.shape or not np.isfinite(predicted).all():
        raise ValueError("compiled denoising plugin returned the wrong image shape")
    return np.clip(predicted[0], 0.0, 1.0)


def main():
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    loader = MyDataLoader()
    train_data, validation_data = loader.get_data()
    if not isinstance(train_data, list) or not isinstance(validation_data, list):
        raise ValueError("released denoising MyDataLoader must return two lists")
    if not train_data or not validation_data:
        raise ValueError("released denoising loader emitted an empty split")
    train_inputs = []
    train_targets = []
    for row in train_data:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ValueError("released denoising training row contract drifted")
        dirty = _jsmb_image_rows(row[0], "dirty")
        clean = _jsmb_image_rows(row[1], "clean")
        if dirty.shape != clean.shape:
            raise ValueError("dirty and clean training images differ in shape")
        train_inputs.append(dirty)
        train_targets.append(clean)
    validation_model = fit_model(
        train_inputs, train_targets, seed=JSMB_AGENT_SEED, threads=JSMB_THREADS
    )
    squared_error = 0.0
    pixel_count = 0
    oof_parts = []
    validation_inputs = []
    validation_targets = []
    for row in validation_data:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ValueError("released denoising validation row contract drifted")
        dirty = _jsmb_image_rows(row[0], "dirty")
        clean = _jsmb_image_rows(row[1], "clean")
        image_id = str(row[2])
        if dirty.shape != clean.shape:
            raise ValueError("dirty and clean validation images differ in shape")
        predicted = _jsmb_denoise_one(validation_model, dirty)
        difference = predicted - clean
        squared_error += float(np.sum(difference * difference))
        pixel_count += int(difference.size)
        oof_parts.append(predicted.reshape(-1))
        validation_inputs.append(dirty)
        validation_targets.append(clean)
    if pixel_count <= 0:
        raise ValueError("released denoising validation split has no pixels")
    metric = float(np.sqrt(squared_error / pixel_count))
    # This pinned released loader exposes validation through get_data but keeps
    # the public competition-test capability on ``loader.test_dir``.  Consume
    # that explicit loader-owned path with its own ``load_grayscale`` helper;
    # never guess another path and fail closed if the released capability drifts.
    if not isinstance(getattr(loader, "test_dir", None), str) or not os.path.isdir(loader.test_dir):
        raise ValueError("released denoising loader lacks its public test capability")
    entries = list(os.scandir(loader.test_dir))
    if any(entry.is_symlink() or (not entry.is_file(follow_symlinks=False)) for entry in entries):
        raise ValueError("released denoising public test directory contains an unsafe entry")
    test_files = [entry for entry in entries if entry.name.casefold().endswith(".png")]
    if len(test_files) != len(entries) or not test_files:
        raise ValueError("released denoising public test inventory drifted")
    test_files.sort(
        key=lambda entry: (
            0 if entry.name.rsplit(".", 1)[0].isdigit() else 1,
            int(entry.name.rsplit(".", 1)[0]) if entry.name.rsplit(".", 1)[0].isdigit() else entry.name,
        )
    )
    final_model = fit_model(
        train_inputs + validation_inputs,
        train_targets + validation_targets,
        seed=JSMB_AGENT_SEED,
        threads=JSMB_THREADS,
    )
    pixel_ids = []
    pixel_values = []
    observed_image_ids = set()
    for entry in test_files:
        image_id = entry.name.rsplit(".", 1)[0]
        if not image_id or image_id in observed_image_ids:
            raise ValueError("released denoising public test IDs are invalid")
        observed_image_ids.add(image_id)
        dirty = _jsmb_image_rows(load_grayscale(entry.path), "public test")
        predicted = _jsmb_denoise_one(final_model, dirty)
        for row_index in range(predicted.shape[0]):
            for column_index in range(predicted.shape[1]):
                pixel_ids.append(image_id + "_" + str(row_index + 1) + "_" + str(column_index + 1))
                pixel_values.append(float(predicted[row_index, column_index]))
    frame = pd.DataFrame({"id": pixel_ids, "value": pixel_values})
    _jsmb_finish(
        frame,
        np.concatenate(oof_parts),
        "rmse",
        "minimize",
        metric,
        started_wall,
        started_cpu,
    )


if __name__ == "__main__":
    main()
'''


_JIGSAW_BODY = r'''
from sklearn.metrics import roc_auc_score


def _jsmb_positive_probability(model, texts):
    values = np.asarray(predict_model(model, texts), dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("compiled multilabel plugin returned the wrong probability shape")
    return np.clip(values[:, 1], 0.0, 1.0)


def main():
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    train_data, test_data = MyDataLoader().get_data()
    if set(train_data) != {"train_df", "tokenizer", "label_cols", "max_len", "n_folds", "has_val_csv"}:
        raise ValueError("released Jigsaw train loader contract drifted")
    if set(test_data) != {"test_df", "tokenizer", "label_cols", "max_len"}:
        raise ValueError("released Jigsaw test loader contract drifted")
    label_columns = tuple(str(value) for value in train_data["label_cols"])
    if label_columns != tuple(JSMB_TARGET_COLUMNS[1:]) or tuple(test_data["label_cols"]) != label_columns:
        raise ValueError("released Jigsaw labels differ from sample submission")
    train_frame = train_data["train_df"]
    test_frame = test_data["test_df"]
    required_train_columns = {"id", "comment_text", "fold", "is_external_val"}.union(label_columns)
    if not isinstance(train_frame, pd.DataFrame) or required_train_columns.difference(train_frame.columns):
        raise ValueError("released Jigsaw training frame schema drifted")
    if not isinstance(test_frame, pd.DataFrame) or {"id", "comment_text"}.difference(test_frame.columns):
        raise ValueError("released Jigsaw test frame schema drifted")
    validation_mask = train_frame["fold"].to_numpy() == 0
    training_mask = ~validation_mask
    if not validation_mask.any() or not training_mask.any():
        raise ValueError("released Jigsaw fold zero is not a valid public split")
    training_text = train_frame.loc[training_mask, "comment_text"].astype(str).to_numpy()
    validation_text = train_frame.loc[validation_mask, "comment_text"].astype(str).to_numpy()
    test_text = test_frame["comment_text"].astype(str).to_numpy()
    oof_columns = []
    test_columns = []
    auc_values = []
    for label_index, label in enumerate(label_columns):
        y_train = train_frame.loc[training_mask, label].to_numpy(dtype=int)
        y_val = train_frame.loc[validation_mask, label].to_numpy(dtype=int)
        if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_val)) != {0, 1}:
            raise ValueError("released Jigsaw public split lacks both classes for " + label)
        model = fit_model(
            training_text,
            y_train,
            seed=JSMB_AGENT_SEED + label_index,
            threads=JSMB_THREADS,
        )
        validation_prediction = _jsmb_positive_probability(model, validation_text)
        oof_columns.append(validation_prediction)
        auc_values.append(float(roc_auc_score(y_val, validation_prediction)))
        full_model = fit_model(
            train_frame["comment_text"].astype(str).to_numpy(),
            train_frame[label].to_numpy(dtype=int),
            seed=JSMB_AGENT_SEED + label_index,
            threads=JSMB_THREADS,
        )
        test_columns.append(_jsmb_positive_probability(full_model, test_text))
    oof = np.column_stack(oof_columns)
    test_predictions = np.column_stack(test_columns)
    frame = pd.DataFrame(test_predictions, columns=list(label_columns))
    frame.insert(0, "id", test_frame["id"].to_numpy())
    _jsmb_finish(
        frame,
        oof,
        "mean_columnwise_roc_auc",
        "maximize",
        float(np.mean(auc_values)),
        started_wall,
        started_cpu,
    )


if __name__ == "__main__":
    main()
'''


_LEAF_BODY = r'''
from sklearn.metrics import log_loss


def _jsmb_multiclass_probability(model, values, class_count):
    predicted = np.asarray(predict_model(model, values), dtype=float)
    if predicted.ndim != 2 or predicted.shape[1] != class_count:
        raise ValueError("compiled leaf plugin returned the wrong class count")
    if not np.isfinite(predicted).all():
        raise ValueError("compiled leaf plugin returned non-finite probabilities")
    predicted = np.clip(predicted, 1e-12, 1.0)
    totals = predicted.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("compiled leaf plugin returned zero probability mass")
    return predicted / totals


def main():
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    train_data, test_data = MyDataLoader().get_data()
    if set(train_data) != {"X_train", "y_train", "X_val", "y_val", "class_weights", "num_classes", "class_names"}:
        raise ValueError("released leaf train loader contract drifted")
    if set(test_data) != {"X_test", "test_ids", "class_names"}:
        raise ValueError("released leaf test loader contract drifted")
    class_names = tuple(str(value) for value in list(train_data["class_names"]))
    if class_names != tuple(JSMB_TARGET_COLUMNS[1:]) or tuple(map(str, test_data["class_names"])) != class_names:
        raise ValueError("released leaf class names differ from sample submission")
    if int(train_data["num_classes"]) != len(class_names):
        raise ValueError("released leaf class count drifted")
    X_train = np.asarray(train_data["X_train"], dtype=float)
    X_val = np.asarray(train_data["X_val"], dtype=float)
    y_train = np.asarray(train_data["y_train"], dtype=int)
    y_val = np.asarray(train_data["y_val"], dtype=int)
    X_test = np.asarray(test_data["X_test"], dtype=float)
    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("released leaf feature and label lengths drifted")
    model = fit_model(X_train, y_train, seed=JSMB_AGENT_SEED, threads=JSMB_THREADS)
    oof = _jsmb_multiclass_probability(model, X_val, len(class_names))
    metric = float(log_loss(y_val, oof, labels=np.arange(len(class_names))))
    final_model = fit_model(
        np.concatenate([X_train, X_val], axis=0),
        np.concatenate([y_train, y_val], axis=0),
        seed=JSMB_AGENT_SEED,
        threads=JSMB_THREADS,
    )
    test_predictions = _jsmb_multiclass_probability(final_model, X_test, len(class_names))
    identifiers = np.asarray(test_data["test_ids"])
    if len(identifiers) != len(test_predictions):
        raise ValueError("released leaf test IDs and features differ in length")
    frame = pd.DataFrame(test_predictions, columns=list(class_names))
    frame.insert(0, "id", identifiers)
    _jsmb_finish(
        frame,
        oof,
        "multiclass_log_loss",
        "minimize",
        metric,
        started_wall,
        started_cpu,
    )


if __name__ == "__main__":
    main()
'''


_NOMAD_BODY = r'''
def _jsmb_regression(model, values):
    predicted = np.asarray(predict_model(model, values), dtype=float).reshape(-1)
    if not np.isfinite(predicted).all():
        raise ValueError("compiled NOMAD plugin returned non-finite predictions")
    return predicted


def main():
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    train_data, test_data = MyDataLoader().get_data()
    if set(train_data) != {"X_train", "X_val", "y1_train", "y1_val", "y2_train", "y2_val", "cat_features", "feature_cols", "X_full", "y1_full", "y2_full"}:
        raise ValueError("released NOMAD train loader contract drifted")
    if set(test_data) != {"X_test", "test_ids"}:
        raise ValueError("released NOMAD test loader contract drifted")
    X_train = np.asarray(train_data["X_train"], dtype=float)
    X_val = np.asarray(train_data["X_val"], dtype=float)
    X_full = np.asarray(train_data["X_full"], dtype=float)
    X_test = np.asarray(test_data["X_test"], dtype=float)
    y_train_columns = [
        np.asarray(train_data["y1_train"], dtype=float),
        np.asarray(train_data["y2_train"], dtype=float),
    ]
    y_val_columns = [
        np.asarray(train_data["y1_val"], dtype=float),
        np.asarray(train_data["y2_val"], dtype=float),
    ]
    y_full_columns = [
        np.asarray(train_data["y1_full"], dtype=float),
        np.asarray(train_data["y2_full"], dtype=float),
    ]
    validation_columns = []
    test_columns = []
    rmsle_values = []
    for target_index in range(2):
        if len(X_train) != len(y_train_columns[target_index]) or len(X_val) != len(y_val_columns[target_index]):
            raise ValueError("released NOMAD target lengths drifted")
        model = fit_model(
            X_train,
            y_train_columns[target_index],
            seed=JSMB_AGENT_SEED + target_index,
            threads=JSMB_THREADS,
        )
        validation_log_prediction = _jsmb_regression(model, X_val)
        rmsle_values.append(
            float(np.sqrt(np.mean((validation_log_prediction - y_val_columns[target_index]) ** 2)))
        )
        validation_columns.append(np.maximum(np.expm1(validation_log_prediction), 0.0))
        final_model = fit_model(
            X_full,
            y_full_columns[target_index],
            seed=JSMB_AGENT_SEED + target_index,
            threads=JSMB_THREADS,
        )
        test_log_prediction = _jsmb_regression(final_model, X_test)
        test_columns.append(np.maximum(np.expm1(test_log_prediction), 0.0))
    oof = np.column_stack(validation_columns)
    predictions = np.column_stack(test_columns)
    identifiers = np.asarray(test_data["test_ids"])
    if len(identifiers) != len(predictions):
        raise ValueError("released NOMAD test IDs and features differ in length")
    frame = pd.DataFrame(predictions, columns=list(JSMB_TARGET_COLUMNS[1:]))
    frame.insert(0, "id", identifiers)
    _jsmb_finish(
        frame,
        oof,
        "mean_columnwise_rmsle",
        "minimize",
        float(np.mean(rmsle_values)),
        started_wall,
        started_cpu,
    )


if __name__ == "__main__":
    main()
'''


_ENGLISH_NORMALIZATION_BODY = r'''
def _jsmb_training_pairs(mem_counts):
    inputs = []
    targets = []
    if not isinstance(mem_counts, dict):
        raise ValueError("released English memorization map contract drifted")
    for before in sorted(mem_counts, key=lambda value: str(value)):
        counts = mem_counts[before]
        if not hasattr(counts, "items"):
            raise ValueError("released English memorization counts drifted")
        checked = []
        for after, raw_count in sorted(counts.items(), key=lambda item: str(item[0])):
            if isinstance(raw_count, bool) or not isinstance(raw_count, (int, np.integer)) or int(raw_count) <= 0:
                raise ValueError("released English memorization count is invalid")
            checked.append((str(after), int(raw_count)))
        maximum = max(raw_count for _, raw_count in checked)
        for after, raw_count in checked:
            if raw_count == maximum:
                repetitions = 64
            else:
                repetitions = max(1, min(63, int(round(64.0 * raw_count / maximum))))
            # Preserve the dominant empirical mapping while bounding materialization cost.
            for _ in range(repetitions):
                inputs.append(str(before))
                targets.append(after)
    if not inputs:
        raise ValueError("released English loader exposed no trainable normalization pairs")
    return inputs, targets


def _jsmb_english_predict(model, inputs, mem_counts, norm_cache):
    compiled = np.asarray(predict_model(model, inputs), dtype=str).reshape(-1)
    if len(compiled) != len(inputs):
        raise ValueError("compiled English normalization plugin returned the wrong length")
    output = []
    for index, before in enumerate(inputs):
        if before in mem_counts:
            output.append(compiled[index])
        else:
            output.append(str(norm_cache.get(before, compiled[index])))
    return np.asarray(output, dtype=str)


def main():
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    train_data, test_frame = MyDataLoader().get_data()
    if set(train_data) != {"total_counts", "rb_correct_counts", "bad_befores", "mem_counts", "left_counts", "right_counts", "tri_counts", "val_df", "norm_cache"}:
        raise ValueError("released English normalization train loader contract drifted")
    if not isinstance(test_frame, pd.DataFrame) or set(test_frame.columns) != {"sentence_id", "token_id", "before"}:
        raise ValueError("released English normalization test frame contract drifted")
    validation_frame = train_data["val_df"]
    if not isinstance(validation_frame, pd.DataFrame) or {"sentence_id", "token_id", "before", "after"}.difference(validation_frame.columns):
        raise ValueError("released English normalization validation frame contract drifted")
    train_inputs, train_targets = _jsmb_training_pairs(train_data["mem_counts"])
    model = fit_model(
        train_inputs,
        train_targets,
        seed=JSMB_AGENT_SEED,
        threads=JSMB_THREADS,
    )
    validation_inputs = validation_frame["before"].astype(str).tolist()
    validation_targets = validation_frame["after"].astype(str).to_numpy()
    oof = _jsmb_english_predict(
        model, validation_inputs, train_data["mem_counts"], train_data["norm_cache"]
    )
    if len(oof) != len(validation_targets):
        raise ValueError("compiled English normalization plugin returned the wrong length")
    metric = float(np.mean(oof == validation_targets))
    final_model = fit_model(
        train_inputs,
        train_targets,
        seed=JSMB_AGENT_SEED,
        threads=JSMB_THREADS,
    )
    test_inputs = test_frame["before"].astype(str).tolist()
    test_predictions = _jsmb_english_predict(
        final_model, test_inputs, train_data["mem_counts"], train_data["norm_cache"]
    )
    if len(test_predictions) != len(test_frame):
        raise ValueError("compiled English normalization plugin returned the wrong test length")
    identifiers = (
        test_frame["sentence_id"].astype(str)
        + "_"
        + test_frame["token_id"].astype(str)
    )
    frame = pd.DataFrame({"id": identifiers.to_numpy(), "after": test_predictions})
    _jsmb_finish(
        frame,
        oof,
        "token_accuracy",
        "maximize",
        metric,
        started_wall,
        started_cpu,
    )


if __name__ == "__main__":
    main()
'''


_RUSSIAN_NORMALIZATION_BODY = r'''
def _jsmb_reconstruct_rows(train_data, test_data):
    X_word = np.asarray(train_data["X_word"])
    y_norm = np.asarray(train_data["y_norm"], dtype=int).reshape(-1)
    sentence_ids = np.asarray(train_data["sentence_ids"]).reshape(-1)
    test_word = np.asarray(test_data["test_word_seq"])
    test_ambiguous = test_data["test_ambig"]
    token_map = test_data["token_map"]
    center = int(train_data["window_size"])
    if X_word.ndim != 2 or test_word.ndim != 2 or X_word.shape[1] <= center or test_word.shape[1] <= center:
        raise ValueError("released Russian center-token sequence contract drifted")
    if len(X_word) != len(y_norm) or len(X_word) != len(sentence_ids) or len(test_word) != len(test_ambiguous):
        raise ValueError("released Russian sequence lengths drifted")
    code_to_before = {}
    conflicted = set()
    for row_index, before in enumerate(test_ambiguous["before"].astype(str).tolist()):
        code = int(test_word[row_index, center])
        if code <= 0:
            continue
        previous = code_to_before.get(code)
        if previous is not None and previous != before:
            conflicted.add(code)
        else:
            code_to_before[code] = before
    for code in conflicted:
        code_to_before.pop(code, None)
    before_rows = []
    after_rows = []
    sentence_rows = []
    for row_index in range(len(X_word)):
        before = code_to_before.get(int(X_word[row_index, center]))
        if before is None:
            continue
        candidates = token_map.get(before)
        target_index = int(y_norm[row_index])
        if not isinstance(candidates, (list, tuple)) or not 0 <= target_index < len(candidates):
            continue
        before_rows.append(before)
        after_rows.append(str(candidates[target_index]))
        sentence_rows.append(sentence_ids[row_index])
    if len(before_rows) < 2:
        raise ValueError("released Russian loader cannot reconstruct enough public token rows")
    return np.asarray(before_rows, dtype=str), np.asarray(after_rows, dtype=str), np.asarray(sentence_rows)


def _jsmb_russian_split(sentence_ids, fixed_validation_ids):
    if fixed_validation_ids is not None and len(fixed_validation_ids) > 0:
        validation = np.isin(sentence_ids, list(fixed_validation_ids))
    else:
        unique_sentences = sorted(set(sentence_ids.tolist()), key=lambda value: str(value))
        validation_sentences = set(unique_sentences[::5])
        validation = np.asarray([value in validation_sentences for value in sentence_ids], dtype=bool)
    training = ~validation
    if not validation.any() or not training.any():
        raise ValueError("released Russian public validation split is empty")
    return training, validation


def main():
    started_wall = time.monotonic()
    started_cpu = time.process_time()
    train_data, test_data = MyDataLoader().get_data()
    expected_train = {"X_word", "X_suffix", "X_prefix", "X_case", "X_uidx", "y_norm", "y_class", "sentence_ids", "val_sentence_ids", "vocab_size", "suffix_vocab_size", "prefix_vocab_size", "max_variants", "window_size", "max_char_len", "num_classes", "char_vocab_size", "char_matrix"}
    expected_test = {"test_ambig", "test_nonambig", "test_word_seq", "test_suffix_seq", "test_prefix_seq", "test_case_seq", "test_uidx_seq", "word_cols", "token_map", "default_after_map"}
    if set(train_data) != expected_train or set(test_data) != expected_test:
        raise ValueError("released Russian normalization loader contract drifted")
    if not isinstance(test_data["test_ambig"], pd.DataFrame) or not isinstance(test_data["test_nonambig"], pd.DataFrame):
        raise ValueError("released Russian normalization test frames drifted")
    before_rows, after_rows, sentence_rows = _jsmb_reconstruct_rows(train_data, test_data)
    training_mask, validation_mask = _jsmb_russian_split(
        sentence_rows, train_data["val_sentence_ids"]
    )
    model = fit_model(
        before_rows[training_mask].tolist(),
        after_rows[training_mask].tolist(),
        seed=JSMB_AGENT_SEED,
        threads=JSMB_THREADS,
    )
    oof = np.asarray(
        predict_model(model, before_rows[validation_mask].tolist()), dtype=str
    ).reshape(-1)
    validation_targets = after_rows[validation_mask]
    if len(oof) != len(validation_targets):
        raise ValueError("compiled Russian normalization plugin returned the wrong validation length")
    metric = float(np.mean(oof == validation_targets))
    final_model = fit_model(
        before_rows.tolist(),
        after_rows.tolist(),
        seed=JSMB_AGENT_SEED,
        threads=JSMB_THREADS,
    )
    test_ambiguous = test_data["test_ambig"].copy()
    test_nonambiguous = test_data["test_nonambig"].copy()
    ambiguous_predictions = np.asarray(
        predict_model(final_model, test_ambiguous["before"].astype(str).tolist()), dtype=str
    ).reshape(-1)
    if len(ambiguous_predictions) != len(test_ambiguous):
        raise ValueError("compiled Russian normalization plugin returned the wrong ambiguous test length")
    test_ambiguous["after"] = ambiguous_predictions
    default_after_map = test_data["default_after_map"]
    if not isinstance(default_after_map, dict):
        raise ValueError("released Russian default normalization map drifted")
    test_nonambiguous["after"] = [
        str(default_after_map.get(before, before))
        for before in test_nonambiguous["before"].astype(str).tolist()
    ]
    test_full = pd.concat([test_ambiguous, test_nonambiguous], axis=0).sort_index()
    if {"sentence_id", "token_id", "before"}.difference(test_full.columns):
        raise ValueError("released Russian normalization test columns drifted")
    identifiers = (
        test_full["sentence_id"].astype(str)
        + "_"
        + test_full["token_id"].astype(str)
    )
    frame = pd.DataFrame({"id": identifiers.to_numpy(), "after": test_full["after"].astype(str).to_numpy()})
    _jsmb_finish(
        frame,
        oof,
        "token_accuracy",
        "maximize",
        metric,
        started_wall,
        started_cpu,
    )


if __name__ == "__main__":
    main()
'''


_TASK_WRAPPERS = {
    "aerial-cactus-identification": _COMMON_RUNTIME + _AERIAL_BODY,
    "denoising-dirty-documents": _COMMON_RUNTIME + _DENOISING_BODY,
    "jigsaw-toxic-comment-classification-challenge": _COMMON_RUNTIME + _JIGSAW_BODY,
    "leaf-classification": _COMMON_RUNTIME + _LEAF_BODY,
    "nomad2018-predict-transparent-conductors": _COMMON_RUNTIME + _NOMAD_BODY,
    "text-normalization-challenge-english-language": _COMMON_RUNTIME + _ENGLISH_NORMALIZATION_BODY,
    "text-normalization-challenge-russian-language": _COMMON_RUNTIME + _RUSSIAN_NORMALIZATION_BODY,
}

_TEXT_PRESETS = {
    "word_tfidf_logreg",
    "char_tfidf_logreg",
    "word_char_tfidf_logreg",
    "word_tfidf_complement_nb",
    "hashing_sgd_logloss",
}
_TABULAR_PRESETS = {
    "scaled_linear",
    "robust_linear",
    "hist_gradient_boosting",
    "random_forest",
    "extra_trees",
}
_IMAGE_PRESETS = {
    "flat_logreg",
    "pooled_logreg",
    "flat_sgd_logloss",
    "random_forest_pixels",
    "extra_trees_pixels",
}
_DENOISING_PRESETS = {
    "identity_denoiser",
    "median_filter",
    "gaussian_filter",
    "uniform_filter",
    "wiener_filter",
}
_TOKEN_PRESETS = {
    "identity_tokens",
    "lowercase_tokens",
    "frequency_dictionary",
    "numeric_rules",
    "hybrid_dictionary_rules",
}
_TASK_PRESETS = {
    "spooky-author-identification": _TEXT_PRESETS,
    "aerial-cactus-identification": _IMAGE_PRESETS,
    "denoising-dirty-documents": _DENOISING_PRESETS,
    "jigsaw-toxic-comment-classification-challenge": _TEXT_PRESETS,
    "leaf-classification": _TABULAR_PRESETS,
    "nomad2018-predict-transparent-conductors": _TABULAR_PRESETS,
    "text-normalization-challenge-english-language": _TOKEN_PRESETS,
    "text-normalization-challenge-russian-language": _TOKEN_PRESETS,
}

_FIXED_COLUMNS = {
    "spooky-author-identification": ("id", "EAP", "HPL", "MWS"),
    "aerial-cactus-identification": ("id", "has_cactus"),
    "denoising-dirty-documents": ("id", "value"),
    "jigsaw-toxic-comment-classification-challenge": (
        "id",
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
    ),
    "nomad2018-predict-transparent-conductors": (
        "id",
        "formation_energy_ev_natom",
        "bandgap_energy_ev",
    ),
    "text-normalization-challenge-english-language": ("id", "after"),
    "text-normalization-challenge-russian-language": ("id", "after"),
}


def _render_new_wrapper(
    template: str,
    *,
    task_id: str,
    agent_seed: int,
    threads: int,
    target_columns: tuple[str, ...],
    plugin_sha256: str,
) -> str:
    replacements = {
        "__TASK_ID__": repr(task_id),
        "__AGENT_SEED__": str(agent_seed),
        "__THREADS__": str(threads),
        "__TARGET_COLUMNS__": repr(target_columns),
        "__PLUGIN_SHA256__": repr(plugin_sha256),
    }
    rendered = template
    for marker, value in replacements.items():
        if rendered.count(marker) != 1:
            raise DataMasterTemplateError("wrapper placeholder contract drifted")
        rendered = rendered.replace(marker, value)
    if re.search(r"__[A-Z][A-Z_]*__", rendered):
        raise DataMasterTemplateError("wrapper contains an unresolved placeholder")
    return rendered


def render_datamaster_algorithm(
    *,
    task_id: str,
    agent_seed: int,
    compiled: CompiledCandidate,
    submission_contract: Mapping[str, Any],
    threads: int = 8,
) -> DataMasterAlgorithm:
    """Render a hash-bound executable template for one released loader."""

    if agent_seed not in {0, 1, 2}:
        raise DataMasterTemplateError("agent seed must be 0, 1, or 2")
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 8:
        raise DataMasterTemplateError("thread count must be between one and eight")
    audit_generated_source(compiled.plugin_source)
    plugin_sha256 = compiled.artifact_hashes["plugin_py"]
    columns = submission_contract.get("columns")
    if (
        not isinstance(columns, (list, tuple))
        or len(columns) < 2
        or any(
            not isinstance(column, str)
            or not column
            or len(column) > 240
            or "\x00" in column
            for column in columns
        )
        or columns[0] != "id"
    ):
        raise DataMasterTemplateError("submission contract must begin with id")
    sample_columns = tuple(columns)
    if len(set(sample_columns)) != len(sample_columns):
        raise DataMasterTemplateError("submission columns must be unique")
    if task_id not in _TASK_PRESETS:
        raise DataMasterTemplateError(
            f"released-loader wrapper is not implemented yet for {task_id}"
        )
    if compiled.preset not in _TASK_PRESETS[task_id]:
        raise DataMasterTemplateError(
            f"compiled preset {compiled.preset!r} is incompatible with {task_id}"
        )
    if task_id == "leaf-classification":
        if len(sample_columns) < 3:
            raise DataMasterTemplateError(
                "leaf sample submission must contain id plus species columns"
            )
    elif sample_columns != _FIXED_COLUMNS[task_id]:
        label = "Spooky" if task_id == "spooky-author-identification" else task_id
        raise DataMasterTemplateError(f"{label} submission columns drifted")

    plugin = _strip_future_import(compiled.plugin_source)
    if task_id == "spooky-author-identification":
        wrapper = _SPOOKY_WRAPPER.format(
            task_id=task_id,
            agent_seed=agent_seed,
            threads=int(threads),
            target_columns=sample_columns[1:],
            plugin_sha256=plugin_sha256,
        )
    else:
        wrapper = _render_new_wrapper(
            _TASK_WRAPPERS[task_id],
            task_id=task_id,
            agent_seed=agent_seed,
            threads=int(threads),
            target_columns=sample_columns,
            plugin_sha256=plugin_sha256,
        )
    source = plugin.rstrip() + "\n\n" + wrapper.lstrip()
    # Canonical metadata is embedded indirectly through exact constants.  This
    # extra serialization call ensures no non-finite or exotic contract value
    # was accepted before hashing the executable bytes.
    canonical_json(
        {
            "task_id": task_id,
            "agent_seed": agent_seed,
            "candidate_id": compiled.candidate_id,
            "preset": compiled.preset,
            "sample_columns": list(sample_columns),
            "plugin_sha256": plugin_sha256,
        }
    )
    result = DataMasterAlgorithm(
        task_id=task_id,
        agent_seed=agent_seed,
        candidate_id=compiled.candidate_id,
        preset=compiled.preset,
        source=source,
        source_sha256=sha256_text(source),
        plugin_sha256=plugin_sha256,
        loader_contract="released.MyDataLoader.get_data.v1",
    )
    result.validate()
    return result
