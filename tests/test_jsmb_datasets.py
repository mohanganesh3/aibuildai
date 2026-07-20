from __future__ import annotations

import csv
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import src.jsmb_datasets as datasets_module
from src.jsmb_datasets import (
    LOW_FIDELITY_TRAIN_CAPS,
    DatasetMaterializationError,
    build_candidate_submission,
    load_prepared_public,
)
from src.jsmb_tasks import JSMB_TASK_IDS


FAMILIES = {
    "aerial-cactus-identification": "binary",
    "denoising-dirty-documents": "denoising",
    "jigsaw-toxic-comment-classification-challenge": "multilabel",
    "leaf-classification": "multiclass",
    "nomad2018-predict-transparent-conductors": "regression",
    "spooky-author-identification": "multiclass",
    "text-normalization-challenge-english-language": "token",
    "text-normalization-challenge-russian-language": "token",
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


def _write_csv_zip(path: Path, member: str, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, _csv_bytes(columns, rows))


def _png_bytes(value: int, *, rgb: bool) -> bytes:
    if rgb:
        array = np.full((3, 3, 3), value, dtype=np.uint8)
        array[1, 1] = np.asarray([value, min(255, value + 1), max(0, value - 1)])
        image = Image.fromarray(array, mode="RGB")
    else:
        array = np.arange(9, dtype=np.uint8).reshape(3, 3) + np.uint8(value)
        image = Image.fromarray(array, mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _write_png(path: Path, value: int, *, rgb: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(value, rgb=rgb))


def _public(data_root: Path, task_id: str) -> Path:
    public = data_root / task_id / "prepared" / "public"
    public.mkdir(parents=True)
    (public / "description.md").write_text(
        f"# {task_id}\nSynthetic prepared-public research fixture.\n", encoding="utf-8"
    )
    return public


def _make_aerial(data_root: Path) -> None:
    task = "aerial-cactus-identification"
    public = _public(data_root, task)
    train_rows = [[f"tr{index}.png", index % 2] for index in range(6)]
    test_ids = ["te0.png", "te1.png"]
    _write_csv(public / "train.csv", ["id", "has_cactus"], train_rows)
    with zipfile.ZipFile(public / "train.zip", "w") as archive:
        for index, (identifier, _) in enumerate(train_rows):
            archive.writestr(f"train/{identifier}", _png_bytes(30 + index * 20, rgb=True))
    with zipfile.ZipFile(public / "test.zip", "w") as archive:
        for index, identifier in enumerate(test_ids):
            archive.writestr(f"test/{identifier}", _png_bytes(60 + index * 100, rgb=True))
    _write_csv(
        public / "sample_submission.csv",
        ["id", "has_cactus"],
        [[identifier, 0.5] for identifier in test_ids],
    )


def _make_denoising(data_root: Path) -> None:
    task = "denoising-dirty-documents"
    public = _public(data_root, task)
    for index in range(3):
        _write_png(public / "train" / f"{index}.png", 10 + index)
        _write_png(public / "train_cleaned" / f"{index}.png", 5 + index)
    for index in (10, 11):
        _write_png(public / "test" / f"{index}.png", index)
    rows = []
    for image_id in ("10", "11"):
        for row in range(1, 4):
            for column in range(1, 4):
                rows.append([f"{image_id}_{row}_{column}", 0.5])
    _write_csv(public / "sampleSubmission.csv", ["id", "value"], rows)


def _make_jigsaw(data_root: Path) -> None:
    task = "jigsaw-toxic-comment-classification-challenge"
    public = _public(data_root, task)
    targets = [
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
    ]
    train = []
    for index in range(12):
        labels = [int((index + offset) % (offset + 2) == 0) for offset in range(6)]
        # Guarantee every head has balanced public positives and negatives.
        labels = [int((index >> (offset % 3)) & 1) for offset in range(6)]
        train.append([f"tr{index}", f"comment words row {index}", *labels])
    test = [["te0", "calm public text"], ["te1", "different public text"]]
    _write_csv(public / "train.csv", ["id", "comment_text", *targets], train)
    _write_csv(public / "test.csv", ["id", "comment_text"], test)
    _write_csv(
        public / "sample_submission.csv",
        ["id", *targets],
        [[row[0], *([0.5] * 6)] for row in test],
    )


def _make_leaf(data_root: Path) -> None:
    task = "leaf-classification"
    public = _public(data_root, task)
    train = [
        [index, "A" if index % 2 == 0 else "B", index / 10, "green" if index < 3 else "red"]
        for index in range(6)
    ]
    test = [[20, 0.25, "green"], [21, 0.75, "unknown"]]
    _write_csv(public / "train.csv", ["id", "species", "f1", "color"], train)
    _write_csv(public / "test.csv", ["id", "f1", "color"], test)
    _write_csv(
        public / "sample_submission.csv",
        ["id", "A", "B"],
        [[20, 0.5, 0.5], [21, 0.5, 0.5]],
    )
    for identifier in [row[0] for row in train + test]:
        (public / "images").mkdir(exist_ok=True)
        (public / "images" / f"{identifier}.jpg").write_bytes(b"support-only")


def _make_nomad(data_root: Path) -> None:
    task = "nomad2018-predict-transparent-conductors"
    public = _public(data_root, task)
    targets = ["formation_energy_ev_natom", "bandgap_energy_ev"]
    train = [
        [index, index % 4 + 1, "hex" if index % 2 else "cubic", 0.1 + index / 20, 1.0 + index / 10]
        for index in range(6)
    ]
    test = [[20, 2, "cubic"], [21, 3, "unseen"]]
    _write_csv(public / "train.csv", ["id", "spacegroup", "lattice", *targets], train)
    _write_csv(public / "test.csv", ["id", "spacegroup", "lattice"], test)
    _write_csv(
        public / "sample_submission.csv",
        ["id", *targets],
        [[20, 0.2, 1.1], [21, 0.3, 1.2]],
    )
    for relative in ("train/0/geometry.xyz", "test/20/geometry.xyz"):
        path = public / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("1\nfixture\nH 0 0 0\n", encoding="utf-8")


def _make_spooky(data_root: Path, *, train_rows: int = 9) -> None:
    task = "spooky-author-identification"
    public = _public(data_root, task)
    authors = ("EAP", "HPL", "MWS")
    train = [
        [f"tr{index}", f"{authors[index % 3]} lexical signal row {index}", authors[index % 3]]
        for index in range(train_rows)
    ]
    test = [["te0", "raven night"], ["te1", "ancient ghost"]]
    _write_csv(public / "train.csv", ["id", "text", "author"], train)
    _write_csv(public / "test.csv", ["id", "text"], test)
    _write_csv(
        public / "sample_submission.csv",
        ["id", *authors],
        [["te0", 1 / 3, 1 / 3, 1 / 3], ["te1", 1 / 3, 1 / 3, 1 / 3]],
    )


def _make_seq2seq(data_root: Path, *, russian: bool) -> None:
    language = "russian" if russian else "english"
    task = f"text-normalization-challenge-{language}-language"
    prefix = "ru" if russian else "en"
    public = _public(data_root, task)
    before_values = ["один", "два"] if russian else ["one", "two"]
    train = []
    for sentence in range(3):
        for token in range(2):
            before = before_values[token]
            train.append([sentence, token, "PLAIN", before, before.casefold()])
    test = [[7, 0, before_values[0]], [7, 1, before_values[1]]]
    sample = [[f"{row[0]}_{row[1]}", row[2]] for row in test]
    _write_csv_zip(
        public / f"{prefix}_train.csv.zip",
        f"{prefix}_train.csv",
        ["sentence_id", "token_id", "class", "before", "after"],
        train,
    )
    _write_csv_zip(
        public / f"{prefix}_test_2.csv.zip",
        f"{prefix}_test_2.csv",
        ["sentence_id", "token_id", "before"],
        test,
    )
    _write_csv_zip(
        public / f"{prefix}_sample_submission_2.csv.zip",
        f"{prefix}_sample_submission_2.csv",
        ["id", "after"],
        sample,
    )


def make_task(data_root: Path, task_id: str, *, spooky_rows: int = 9) -> None:
    if task_id == "aerial-cactus-identification":
        _make_aerial(data_root)
    elif task_id == "denoising-dirty-documents":
        _make_denoising(data_root)
    elif task_id == "jigsaw-toxic-comment-classification-challenge":
        _make_jigsaw(data_root)
    elif task_id == "leaf-classification":
        _make_leaf(data_root)
    elif task_id == "nomad2018-predict-transparent-conductors":
        _make_nomad(data_root)
    elif task_id == "spooky-author-identification":
        _make_spooky(data_root, train_rows=spooky_rows)
    elif task_id == "text-normalization-challenge-english-language":
        _make_seq2seq(data_root, russian=False)
    elif task_id == "text-normalization-challenge-russian-language":
        _make_seq2seq(data_root, russian=True)
    else:
        raise AssertionError(task_id)


def _contains_pathlike(value) -> bool:
    if isinstance(value, os.PathLike):
        return True
    if isinstance(value, np.ndarray) and value.dtype == object:
        return any(_contains_pathlike(item) for item in value.flat)
    if isinstance(value, (list, tuple)):
        return any(_contains_pathlike(item) for item in value)
    return False


def _equal_values(first, second) -> None:
    if isinstance(first, np.ndarray):
        np.testing.assert_array_equal(first, second)
    else:
        assert first == second


def _predictions(loaded):
    family = loaded.task.family
    n_test = len(loaded.data.test_ids)
    if family == "binary":
        return np.asarray([[0.2, 0.8], [0.7, 0.3]], dtype=float)
    if family == "multiclass":
        width = len(loaded.task.class_labels)
        return np.full((n_test, width), 1.0 / width, dtype=float)
    if family == "multilabel":
        return np.tile(np.linspace(0.1, 0.6, len(loaded.task.target_names)), (n_test, 1))
    if family == "regression":
        return np.tile(np.asarray([[0.25, 1.25]]), (n_test, 1))
    if family == "denoising":
        return np.asarray(loaded.data.test_inputs, dtype=float).copy()
    if family == "token":
        return np.asarray(loaded.data.test_inputs, dtype=object)
    raise AssertionError(family)


@pytest.mark.parametrize("task_id", JSMB_TASK_IDS)
def test_all_eight_load_to_path_free_physical_data_and_exact_valid_submission(
    tmp_path: Path, task_id: str
):
    data_root = tmp_path / "data"
    make_task(data_root, task_id)
    # The loader must not inventory or read this hostile sibling.
    private = data_root / task_id / "prepared" / "private"
    private.mkdir()
    (private / "answers.csv").write_text("DO NOT READ", encoding="utf-8")

    first = load_prepared_public(data_root, task_id)
    second = load_prepared_public(data_root, task_id)
    assert first.task.family == FAMILIES[task_id]
    first.data.validate(first.task)
    assert len(first.data.folds) == 3
    assert first.fold_sha256 == first.data.fold_sha256
    assert len(first.sampling_sha256) == len(first.data_sha256) == 64
    assert first.to_dict() == second.to_dict()
    assert not _contains_pathlike(first.data.train_inputs)
    assert not _contains_pathlike(first.data.train_targets)
    assert not _contains_pathlike(first.data.test_inputs)
    assert not _contains_pathlike(first.data.test_ids)
    _equal_values(first.data.train_inputs, second.data.train_inputs)
    _equal_values(first.data.train_targets, second.data.train_targets)
    _equal_values(first.data.test_inputs, second.data.test_inputs)

    predictions = _predictions(first)
    one = tmp_path / "submissions" / "candidate-one.csv"
    two = tmp_path / "submissions" / "candidate-two.csv"
    validation_one = build_candidate_submission(first, predictions, one)
    validation_two = build_candidate_submission(first, predictions, two)
    assert one.read_bytes() == two.read_bytes()
    assert validation_one.submission_sha256 == validation_two.submission_sha256
    assert validation_one.columns == first.manifest.sample.columns
    assert validation_one.row_count == first.manifest.sample.row_count
    assert validation_one.score_accessed is False


def test_aerial_loader_scans_each_zip_a_constant_number_of_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_root = tmp_path / "data"
    _make_aerial(data_root)
    original = datasets_module._safe_zip_infos
    calls: list[Path] = []

    def audited(path: Path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(datasets_module, "_safe_zip_infos", audited)
    loaded = load_prepared_public(data_root, "aerial-cactus-identification")
    assert loaded.data.train_inputs.shape[0] == 6
    assert loaded.data.test_inputs.shape[0] == 2
    assert [path.name for path in calls].count("train.zip") == 3
    assert [path.name for path in calls].count("test.zip") == 2


def test_low_fidelity_uses_frozen_cap_stratifies_and_keeps_full_test(tmp_path: Path):
    data_root = tmp_path / "data"
    task_id = "spooky-author-identification"
    cap = LOW_FIDELITY_TRAIN_CAPS[task_id]
    make_task(data_root, task_id, spooky_rows=cap + 9)

    full = load_prepared_public(data_root, task_id, fidelity="full")
    first = load_prepared_public(data_root, task_id, fidelity="low")
    second = load_prepared_public(data_root, task_id, fidelity="low")
    assert len(full.train_row_ids) == cap + 9
    assert len(first.train_row_ids) == cap
    assert first.train_row_cap == cap
    assert first.train_row_ids == second.train_row_ids
    assert first.sampling_sha256 == second.sampling_sha256
    assert first.fold_sha256 == second.fold_sha256
    assert set(np.asarray(first.data.train_targets).tolist()) == {"EAP", "HPL", "MWS"}
    assert first.data.test_ids == full.data.test_ids
    assert first.submission_ids == full.submission_ids


def test_jigsaw_low_fidelity_preserves_rare_heads_in_every_public_fold(
    tmp_path: Path,
):
    data_root = tmp_path / "data"
    task_id = "jigsaw-toxic-comment-classification-challenge"
    make_task(data_root, task_id)
    public = data_root / task_id / "prepared" / "public"
    targets = [
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate",
    ]
    cap = LOW_FIDELITY_TRAIN_CAPS[task_id]
    rows = []
    for index in range(cap + 80):
        # Every head has exactly four deterministic rare positives. A plain
        # hash sample can omit them; the locked sampler must reserve coverage.
        labels = [
            int(index in {column, 70 + column, 140 + column, 210 + column})
            for column in range(len(targets))
        ]
        rows.append([f"tr{index}", f"public comment {index}", *labels])
    _write_csv(public / "train.csv", ["id", "comment_text", *targets], rows)

    loaded = load_prepared_public(data_root, task_id, fidelity="low")
    assert len(loaded.train_row_ids) == cap
    matrix = np.asarray(loaded.data.train_targets, dtype=int)
    for fold in loaded.data.folds:
        validation = matrix[np.asarray(fold.validation_indices, dtype=int)]
        training = matrix[np.asarray(fold.train_indices, dtype=int)]
        for column in range(matrix.shape[1]):
            assert set(validation[:, column].tolist()) == {0, 1}
            assert set(training[:, column].tolist()) == {0, 1}


@pytest.mark.parametrize(
    "task_id",
    [
        "text-normalization-challenge-english-language",
        "text-normalization-challenge-russian-language",
    ],
)
def test_seq2seq_folds_never_split_a_sentence_group(tmp_path: Path, task_id: str):
    data_root = tmp_path / "data"
    make_task(data_root, task_id)
    loaded = load_prepared_public(data_root, task_id)
    sentences = [identifier.rsplit("_", 1)[0] for identifier in loaded.train_row_ids]
    validation_owner = {}
    for fold_number, fold in enumerate(loaded.data.folds):
        valid_sentences = {sentences[index] for index in fold.validation_indices}
        train_sentences = {sentences[index] for index in fold.train_indices}
        assert valid_sentences.isdisjoint(train_sentences)
        for sentence in valid_sentences:
            assert sentence not in validation_owner
            validation_owner[sentence] = fold_number
    assert set(validation_owner) == set(sentences)


def test_denoising_folds_are_image_level_and_pixel_submission_is_row_major(tmp_path: Path):
    data_root = tmp_path / "data"
    task_id = "denoising-dirty-documents"
    make_task(data_root, task_id)
    loaded = load_prepared_public(data_root, task_id)
    seen = []
    for fold in loaded.data.folds:
        seen.extend(fold.validation_indices)
    assert sorted(seen) == list(range(len(loaded.train_row_ids)))

    predictions = np.zeros_like(loaded.data.test_inputs, dtype=float)
    predictions[0] = np.arange(9, dtype=float).reshape(3, 3) / 10.0
    predictions[1] = np.arange(9, dtype=float).reshape(3, 3) / 20.0
    destination = tmp_path / "denoise.csv"
    build_candidate_submission(loaded, predictions, destination)
    with destination.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[1] == ["10_1_1", "0"]
    assert float(rows[9][1]) == pytest.approx(0.8)
    assert rows[10] == ["11_1_1", "0"]


def test_label_like_test_columns_symlinks_and_unsafe_archives_fail_closed(tmp_path: Path):
    data_root = tmp_path / "label-leak"
    make_task(data_root, "spooky-author-identification")
    public = data_root / "spooky-author-identification" / "prepared" / "public"
    _write_csv(
        public / "test.csv",
        ["id", "text", "author"],
        [["te0", "x", "EAP"], ["te1", "y", "HPL"]],
    )
    with pytest.raises(DatasetMaterializationError, match="target leakage-like"):
        load_prepared_public(data_root, "spooky-author-identification")

    data_root = tmp_path / "symlink"
    make_task(data_root, "spooky-author-identification")
    public = data_root / "spooky-author-identification" / "prepared" / "public"
    original = public / "test.csv"
    target = public / "outside.csv"
    target.write_bytes(original.read_bytes())
    original.unlink()
    original.symlink_to(target)
    with pytest.raises(DatasetMaterializationError, match="symlink"):
        load_prepared_public(data_root, "spooky-author-identification")

    data_root = tmp_path / "zip-slip"
    make_task(data_root, "text-normalization-challenge-english-language")
    public = (
        data_root
        / "text-normalization-challenge-english-language"
        / "prepared"
        / "public"
    )
    sample = public / "en_sample_submission_2.csv.zip"
    with zipfile.ZipFile(sample, "w") as archive:
        archive.writestr("../en_sample_submission_2.csv", "id,after\n7_0,one\n")
    with pytest.raises(DatasetMaterializationError, match="unsafe zip member"):
        load_prepared_public(
            data_root, "text-normalization-challenge-english-language"
        )


@pytest.mark.parametrize("task_id", JSMB_TASK_IDS)
def test_submission_builder_rejects_nonfinite_or_wrong_shape_before_write(
    tmp_path: Path, task_id: str
):
    data_root = tmp_path / "data"
    make_task(data_root, task_id)
    loaded = load_prepared_public(data_root, task_id)
    predictions = _predictions(loaded)
    if loaded.task.family == "token":
        bad = np.asarray(["" for _ in range(len(loaded.data.test_ids))], dtype=object)
    else:
        bad = np.asarray(predictions, dtype=float).copy()
        bad.reshape(-1)[0] = np.nan
    destination = tmp_path / "bad.csv"
    with pytest.raises(DatasetMaterializationError):
        build_candidate_submission(loaded, bad, destination)
    assert not destination.exists()

    wrong = np.asarray(predictions)[:-1]
    with pytest.raises(DatasetMaterializationError, match="shape|sample"):
        build_candidate_submission(loaded, wrong, destination)
    assert not destination.exists()


def test_submission_destination_symlink_is_rejected_without_overwriting_target(tmp_path: Path):
    data_root = tmp_path / "data"
    make_task(data_root, "spooky-author-identification")
    loaded = load_prepared_public(data_root, "spooky-author-identification")
    target = tmp_path / "target.txt"
    target.write_text("preserve", encoding="utf-8")
    linked = tmp_path / "candidate.csv"
    linked.symlink_to(target)
    with pytest.raises(DatasetMaterializationError, match="symlink"):
        build_candidate_submission(loaded, _predictions(loaded), linked)
    assert target.read_text(encoding="utf-8") == "preserve"


@pytest.mark.parametrize(
    ("task_id", "mutate"),
    [
        (
            "spooky-author-identification",
            lambda values: values.__setitem__((0, 0), 2.0),
        ),
        (
            "jigsaw-toxic-comment-classification-challenge",
            lambda values: values.__setitem__((0, 0), -0.01),
        ),
        (
            "nomad2018-predict-transparent-conductors",
            lambda values: values.__setitem__((0, 0), -1.0),
        ),
        (
            "denoising-dirty-documents",
            lambda values: values.__setitem__((0, 0, 0), 1.01),
        ),
    ],
)
def test_submission_builder_rejects_out_of_domain_finite_values_before_write(
    tmp_path: Path, task_id: str, mutate
):
    data_root = tmp_path / "data"
    make_task(data_root, task_id)
    loaded = load_prepared_public(data_root, task_id)
    values = np.asarray(_predictions(loaded), dtype=float).copy()
    mutate(values)
    destination = tmp_path / "invalid-domain.csv"
    with pytest.raises(
        DatasetMaterializationError, match=r"\[0, 1\]|sum to one|nonnegative"
    ):
        build_candidate_submission(loaded, values, destination)
    assert not destination.exists()


def _write_sized_page(path: Path, height: int, width: int, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (np.arange(height * width, dtype=np.uint8).reshape(height, width) + np.uint8(value)) % 250
    buffer = io.BytesIO()
    Image.fromarray(array, mode="L").save(buffer, format="PNG")
    path.write_bytes(buffer.getvalue())


def _make_mixed_denoising(data_root: Path, *, bad_pixel_row: bool = False) -> None:
    """Mirror the real corpus: two page heights across train, cleaned, and test."""

    task = "denoising-dirty-documents"
    public = _public(data_root, task)
    sizes = {"0": (4, 3), "1": (2, 3), "2": (4, 3)}
    for image_id, (height, width) in sizes.items():
        _write_sized_page(public / "train" / f"{image_id}.png", height, width, 10)
        _write_sized_page(public / "train_cleaned" / f"{image_id}.png", height, width, 5)
    test_sizes = {"10": (4, 3), "11": (2, 3)}
    for image_id, (height, width) in test_sizes.items():
        _write_sized_page(public / "test" / f"{image_id}.png", height, width, 20)
    rows = []
    for image_id, (height, width) in test_sizes.items():
        for row in range(1, height + 1):
            for column in range(1, width + 1):
                rows.append([f"{image_id}_{row}_{column}", 0.5])
    if bad_pixel_row:
        rows.append(["11_3_1", 0.5])
    _write_csv(public / "sampleSubmission.csv", ["id", "value"], rows)


def test_denoising_mixed_page_sizes_share_one_padded_canvas(tmp_path: Path):
    data_root = tmp_path / "data"
    _make_mixed_denoising(data_root)
    loaded = load_prepared_public(data_root, "denoising-dirty-documents")
    data = loaded.data
    assert data.train_inputs.shape == (3, 4, 3)
    assert data.train_targets.shape == (3, 4, 3)
    assert data.test_inputs.shape == (2, 4, 3)
    # The short page keeps its pixels top-left and is white below its true height.
    short_index = loaded.train_row_ids.index("1")
    assert np.all(data.train_inputs[short_index, 2:, :] == 1.0)
    assert np.all(data.train_targets[short_index, 2:, :] == 1.0)
    assert data.train_inputs[short_index, :2, :].std() > 0

    predictions = np.zeros_like(data.test_inputs, dtype=float)
    predictions[1, 1, 2] = 0.75
    destination = tmp_path / "denoise.csv"
    build_candidate_submission(loaded, predictions, destination)
    with destination.open("r", encoding="utf-8", newline="") as handle:
        rows = {row[0]: row[1] for row in list(csv.reader(handle))[1:]}
    assert float(rows["11_2_3"]) == pytest.approx(0.75)
    assert set(rows) == {
        f"{image_id}_{row}_{column}"
        for image_id, (height, width) in {"10": (4, 3), "11": (2, 3)}.items()
        for row in range(1, height + 1)
        for column in range(1, width + 1)
    }


def test_denoising_sample_pixel_outside_true_page_fails_closed(tmp_path: Path):
    data_root = tmp_path / "data"
    _make_mixed_denoising(data_root, bad_pixel_row=True)
    with pytest.raises(DatasetMaterializationError, match="outside a public test image"):
        load_prepared_public(data_root, "denoising-dirty-documents")
