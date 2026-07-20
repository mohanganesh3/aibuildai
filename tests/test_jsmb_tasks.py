from __future__ import annotations

import csv
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from src.jsmb_tasks import (
    JSMB_TASK_IDS,
    JSMB_TASK_SPECS,
    TaskAdapterError,
    discover_public_task,
    get_task_spec,
    locked_task_frame_sha256,
    load_task_manifest,
    materialize_hash_record,
    validate_submission,
    write_task_manifest,
)


EXPECTED = {
    "aerial-cactus-identification": (
        "image_classification",
        "binary",
        "roc_auc",
        "maximize",
    ),
    "denoising-dirty-documents": (
        "image_to_image",
        "image_to_image",
        "rmse",
        "minimize",
    ),
    "jigsaw-toxic-comment-classification-challenge": (
        "text",
        "multilabel",
        "mean_columnwise_roc_auc",
        "maximize",
    ),
    "leaf-classification": (
        "tabular",
        "multiclass",
        "multiclass_log_loss",
        "minimize",
    ),
    "nomad2018-predict-transparent-conductors": (
        "tabular",
        "regression",
        "mean_columnwise_rmsle",
        "minimize",
    ),
    "spooky-author-identification": (
        "text",
        "multiclass",
        "multiclass_log_loss",
        "minimize",
    ),
    "text-normalization-challenge-english-language": (
        "seq2seq",
        "seq2seq",
        "token_accuracy",
        "maximize",
    ),
    "text-normalization-challenge-russian-language": (
        "seq2seq",
        "seq2seq",
        "token_accuracy",
        "maximize",
    ),
}


def write_csv(path: Path, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def write_csv_zip(path: Path, member: str, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = []
    import io

    text = io.StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(columns)
    writer.writerows(rows)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, text.getvalue().encode("utf-8"))


def write_asset_zip(path: Path, member: str = "image.png") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, b"synthetic-image")


def public_root(data_root: Path, task_id: str) -> Path:
    result = data_root / task_id / "prepared" / "public"
    result.mkdir(parents=True)
    (result / "description.md").write_text(
        f"# Rules for {task_id}\nSynthetic public fixture.\n", encoding="utf-8"
    )
    return result


def make_task(data_root: Path, task_id: str) -> tuple[Path, Path]:
    public = public_root(data_root, task_id)
    submission = data_root / "submissions" / f"{task_id}.csv"
    submission.parent.mkdir(parents=True, exist_ok=True)

    if task_id == "aerial-cactus-identification":
        write_csv(public / "train.csv", ["id", "has_cactus"], [["tr1.png", 1]])
        write_asset_zip(public / "train.zip", "tr1.png")
        write_asset_zip(public / "test.zip", "te1.png")
        columns = ["id", "has_cactus"]
        rows = [["te1.png", 0.2], ["te2.png", 0.8]]
        write_csv(public / "sample_submission.csv", columns, rows)
        write_csv(submission, columns, rows)
    elif task_id == "denoising-dirty-documents":
        for relative in ("train/1.png", "train_cleaned/1.png", "test/2.png"):
            path = public / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"png")
        columns = ["id", "value"]
        rows = [["2_1_1", 0.1], ["2_1_2", 0.9]]
        write_csv(public / "sampleSubmission.csv", columns, rows)
        write_csv(submission, columns, rows)
    elif task_id == "jigsaw-toxic-comment-classification-challenge":
        targets = [
            "toxic",
            "severe_toxic",
            "obscene",
            "threat",
            "insult",
            "identity_hate",
        ]
        write_csv(
            public / "train.csv",
            ["id", "comment_text", *targets],
            [["tr1", "hello", 0, 0, 0, 0, 0, 0]],
        )
        write_csv(public / "test.csv", ["id", "comment_text"], [["te1", "x"], ["te2", "y"]])
        columns = ["id", *targets]
        rows = [["te1", 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], ["te2", 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]]
        write_csv(public / "sample_submission.csv", columns, rows)
        write_csv(submission, columns, rows)
    elif task_id == "leaf-classification":
        write_csv(public / "train.csv", ["id", "species", "f1"], [[1, "A", 0.1]])
        write_csv(public / "test.csv", ["id", "f1"], [[2, 0.2], [3, 0.3]])
        (public / "images").mkdir()
        (public / "images/1.jpg").write_bytes(b"jpg")
        columns = ["id", "species_A", "species_B"]
        rows = [["2", 0.7, 0.3], ["3", 0.2, 0.8]]
        write_csv(public / "sample_submission.csv", columns, rows)
        write_csv(submission, columns, rows)
    elif task_id == "nomad2018-predict-transparent-conductors":
        targets = ["formation_energy_ev_natom", "bandgap_energy_ev"]
        write_csv(public / "train.csv", ["id", "spacegroup", *targets], [[1, 2, 0.1, 1.2]])
        write_csv(public / "test.csv", ["id", "spacegroup"], [[1, 2], [2, 3]])
        for relative in ("train/1/geometry.xyz", "test/1/geometry.xyz"):
            path = public / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("xyz", encoding="utf-8")
        columns = ["id", *targets]
        rows = [["1", 0.2, 1.1], ["2", 0.3, 1.4]]
        write_csv(public / "sample_submission.csv", columns, rows)
        write_csv(submission, columns, rows)
    elif task_id == "spooky-author-identification":
        write_csv(public / "train.csv", ["id", "text", "author"], [["tr1", "x", "EAP"]])
        write_csv(public / "test.csv", ["id", "text"], [["te1", "x"], ["te2", "y"]])
        columns = ["id", "EAP", "HPL", "MWS"]
        rows = [["te1", 0.5, 0.3, 0.2], ["te2", 0.2, 0.2, 0.6]]
        write_csv(public / "sample_submission.csv", columns, rows)
        write_csv(submission, columns, rows)
    elif task_id in {
        "text-normalization-challenge-english-language",
        "text-normalization-challenge-russian-language",
    }:
        prefix = "en" if "english" in task_id else "ru"
        train_columns = ["sentence_id", "token_id", "class", "before", "after"]
        test_columns = ["sentence_id", "token_id", "before"]
        write_csv_zip(
            public / f"{prefix}_train.csv.zip",
            f"{prefix}_train.csv",
            train_columns,
            [[0, 0, "PLAIN", "one", "one"]],
        )
        write_csv_zip(
            public / f"{prefix}_test_2.csv.zip",
            f"{prefix}_test_2.csv",
            test_columns,
            [[0, 0, "one"], [0, 1, "two"]],
        )
        columns = ["id", "after"]
        rows = [["0_0", "one"], ["0_1", "two"]]
        write_csv_zip(
            public / f"{prefix}_sample_submission_2.csv.zip",
            f"{prefix}_sample_submission_2.csv",
            columns,
            rows,
        )
        write_csv(submission, columns, rows)
    else:
        raise AssertionError(task_id)
    return public, submission


def read_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


def test_locked_eight_task_frame_has_exact_ids_modalities_and_directions():
    assert tuple(EXPECTED) == JSMB_TASK_IDS
    assert len(JSMB_TASK_SPECS) == 8
    assert len(locked_task_frame_sha256()) == 64
    for task_id, expected in EXPECTED.items():
        spec = get_task_spec(task_id)
        assert (
            spec.modality,
            spec.submission_family,
            spec.metric_name,
            spec.metric_direction,
        ) == expected
    with pytest.raises(TaskAdapterError, match="outside locked JSMB-8"):
        get_task_spec("not-a-task")


@pytest.mark.parametrize("task_id", JSMB_TASK_IDS)
def test_all_eight_public_adapters_and_valid_submissions(tmp_path: Path, task_id: str):
    data_root = tmp_path / "data"
    public, submission = make_task(data_root, task_id)
    # A hostile sibling proves discovery starts at prepared/public and never scans prepared.
    sibling = public.parent / "private"
    sibling.mkdir()
    (sibling / "answers.csv").write_text("DO NOT READ", encoding="utf-8")

    manifest = discover_public_task(data_root, task_id)
    expected = EXPECTED[task_id]
    assert (
        manifest.modality,
        manifest.submission_family,
        manifest.metric_name,
        manifest.metric_direction,
    ) == expected
    assert manifest.sample.row_count == 2
    assert manifest.sample.columns[0] == "id"
    assert manifest.sample.target_columns
    assert manifest.train_inventory
    assert manifest.test_inventory
    assert len(manifest.rules_sha256) == 64
    assert len(manifest.public_tree_sha256) == 64
    assert all("private" not in record["path"].casefold() for record in manifest.files)

    validated = validate_submission(submission, manifest)
    assert validated.task_id == task_id
    assert validated.row_count == 2
    assert validated.finite_values is True
    assert validated.score_accessed is False
    assert len(validated.validation_sha256) == 64


def test_sample_contract_freezes_dynamic_leaf_classes_and_hash_helpers(tmp_path: Path):
    data = tmp_path / "data"
    _, submission = make_task(data, "leaf-classification")
    manifest = discover_public_task(data, "leaf-classification")
    assert manifest.sample.target_columns == ("species_A", "species_B")
    record = materialize_hash_record(data, "leaf-classification")
    assert record["rules_sha256"] == manifest.rules_sha256
    assert record["public_split_sha256"] == manifest.public_tree_sha256

    destination = tmp_path / "manifest.json"
    written = write_task_manifest(data, "leaf-classification", destination)
    assert written == manifest
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["manifest_sha256"] == manifest.manifest_sha256
    loaded = load_task_manifest(destination)
    assert loaded == written
    assert validate_submission(submission, loaded).score_accessed is False


@pytest.mark.parametrize(
    "task_id,bad_rows,pattern",
    [
        ("aerial-cactus-identification", [["te1.png", "NaN"], ["te2.png", 0.8]], "finite"),
        ("denoising-dirty-documents", [["2_1_1", 1.2], ["2_1_2", 0.9]], "intensity"),
        (
            "jigsaw-toxic-comment-classification-challenge",
            [["te1", 1.1, 0, 0, 0, 0, 0], ["te2", 0, 0, 0, 0, 0, 0]],
            "within",
        ),
        ("leaf-classification", [["2", 0.7, 0.7], ["3", 0.2, 0.8]], "sum to one"),
        (
            "nomad2018-predict-transparent-conductors",
            [["1", -0.2, 1.1], ["2", 0.3, 1.4]],
            "nonnegative",
        ),
        ("spooky-author-identification", [["te1", 0.9, 0.3, 0.2], ["te2", 0.2, 0.2, 0.6]], "sum to one"),
        ("text-normalization-challenge-english-language", [["0_0", ""], ["0_1", "two"]], "invalid sequence"),
        ("text-normalization-challenge-russian-language", [["0_0", "bad\nvalue"], ["0_1", "two"]], "invalid sequence"),
    ],
)
def test_all_eight_task_specific_validators_fail_closed(
    tmp_path: Path, task_id: str, bad_rows, pattern: str
):
    data = tmp_path / "data"
    _, submission = make_task(data, task_id)
    manifest = discover_public_task(data, task_id)
    write_csv(submission, manifest.sample.columns, bad_rows)
    with pytest.raises(TaskAdapterError, match=pattern):
        validate_submission(submission, manifest)


@pytest.mark.parametrize("mutation", ["missing", "extra", "duplicate", "reordered"])
def test_submission_rejects_missing_extra_duplicate_and_reordered_ids(
    tmp_path: Path, mutation: str
):
    data = tmp_path / "data"
    _, submission = make_task(data, "spooky-author-identification")
    manifest = discover_public_task(data, "spooky-author-identification")
    columns, rows = read_rows(submission)
    if mutation == "missing":
        rows = rows[:-1]
    elif mutation == "extra":
        rows.append(["te3", 0.2, 0.3, 0.5])
    elif mutation == "duplicate":
        rows[1][0] = rows[0][0]
    else:
        rows.reverse()
    write_csv(submission, columns, rows)
    with pytest.raises(TaskAdapterError):
        validate_submission(submission, manifest)


def test_submission_rejects_missing_extra_or_duplicate_columns(tmp_path: Path):
    data = tmp_path / "data"
    _, submission = make_task(data, "spooky-author-identification")
    manifest = discover_public_task(data, "spooky-author-identification")
    _, rows = read_rows(submission)
    write_csv(submission, ["id", "EAP", "HPL"], [row[:3] for row in rows])
    with pytest.raises(TaskAdapterError, match="columns/order"):
        validate_submission(submission, manifest)
    write_csv(submission, ["id", "EAP", "HPL", "MWS", "extra"], [row + [0] for row in rows])
    with pytest.raises(TaskAdapterError, match="columns/order"):
        validate_submission(submission, manifest)
    write_csv(submission, ["id", "EAP", "EAP", "MWS"], rows)
    with pytest.raises(TaskAdapterError, match="duplicate columns"):
        validate_submission(submission, manifest)


def test_public_discovery_rejects_symlinks_and_private_shaped_names(tmp_path: Path):
    data = tmp_path / "data"
    public, _ = make_task(data, "spooky-author-identification")
    target = public / "train.csv"
    link = public / "linked.csv"
    link.symlink_to(target)
    with pytest.raises(TaskAdapterError, match="symlink"):
        discover_public_task(data, "spooky-author-identification")
    link.unlink()
    (public / "answers.csv").write_text("id,answer\n1,x\n", encoding="utf-8")
    with pytest.raises(TaskAdapterError, match="forbidden private-shaped"):
        discover_public_task(data, "spooky-author-identification")


def test_public_zip_rejects_path_escape_and_symlink_members(tmp_path: Path):
    data = tmp_path / "data"
    public, _ = make_task(data, "text-normalization-challenge-english-language")
    sample_zip = public / "en_sample_submission_2.csv.zip"
    with zipfile.ZipFile(sample_zip, "w") as archive:
        archive.writestr("../en_sample_submission_2.csv", "id,after\n0_0,one\n")
    with pytest.raises(TaskAdapterError, match="unsafe zip member"):
        discover_public_task(data, "text-normalization-challenge-english-language")


def test_target_leakage_like_public_test_columns_are_rejected(tmp_path: Path):
    data = tmp_path / "data"
    public, _ = make_task(data, "spooky-author-identification")
    write_csv(public / "test.csv", ["id", "text", "author"], [["te1", "x", "EAP"], ["te2", "y", "HPL"]])
    with pytest.raises(TaskAdapterError, match="target leakage-like"):
        discover_public_task(data, "spooky-author-identification")


def test_sample_missing_duplicate_ids_or_drifted_targets_are_rejected(tmp_path: Path):
    data = tmp_path / "data"
    public, _ = make_task(data, "aerial-cactus-identification")
    (public / "sample_submission.csv").unlink()
    with pytest.raises(TaskAdapterError, match="exactly one"):
        discover_public_task(data, "aerial-cactus-identification")

    write_csv(public / "sample_submission.csv", ["id", "wrong"], [["te1.png", 0.5]])
    with pytest.raises(TaskAdapterError, match="target columns drifted"):
        discover_public_task(data, "aerial-cactus-identification")

    write_csv(public / "sample_submission.csv", ["id", "has_cactus"], [["te1.png", 0.5], ["te1.png", 0.5]])
    with pytest.raises(TaskAdapterError, match="duplicated"):
        discover_public_task(data, "aerial-cactus-identification")


def test_public_tree_and_rules_hashes_change_only_with_public_material(tmp_path: Path):
    data = tmp_path / "data"
    public, _ = make_task(data, "spooky-author-identification")
    first = discover_public_task(data, "spooky-author-identification")
    private = public.parent / "private"
    private.mkdir()
    (private / "answers.csv").write_text("secret changed", encoding="utf-8")
    second = discover_public_task(data, "spooky-author-identification")
    assert second.public_tree_sha256 == first.public_tree_sha256
    assert second.rules_sha256 == first.rules_sha256

    (public / "description.md").write_text("new public rules", encoding="utf-8")
    third = discover_public_task(data, "spooky-author-identification")
    assert third.public_tree_sha256 != first.public_tree_sha256
    assert third.rules_sha256 != first.rules_sha256


def test_candidate_submission_symlink_is_rejected(tmp_path: Path):
    data = tmp_path / "data"
    _, submission = make_task(data, "spooky-author-identification")
    manifest = discover_public_task(data, "spooky-author-identification")
    linked = submission.with_name("linked-submission.csv")
    linked.symlink_to(submission)
    with pytest.raises(TaskAdapterError, match="symlink"):
        validate_submission(linked, manifest)
