from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.freeze_product_spec import FreezeError, build_product_spec
from src.integration_contract import inspect_plugin


CANDIDATE = """\
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

def build_model(seed, threads):
    return make_pipeline(
        TfidfVectorizer(max_features=100),
        LogisticRegression(random_state=seed, max_iter=100),
    )
"""

LOADER = """\
def transform_training_rows(rows, rng):
    order = rng.permutation(len(rows))
    return [dict(rows[int(index)]) for index in order]
"""


def write_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True)
    candidate = artifacts / "candidate.py"
    loader = artifacts / "loader.py"
    candidate.write_text(CANDIDATE)
    loader.write_text(LOADER)
    candidate_sha = inspect_plugin(
        candidate, artifact_kind="algorithm", required_function="build_model"
    )["sha256"]
    loader_sha = inspect_plugin(
        loader, artifact_kind="loader", required_function="transform_training_rows"
    )["sha256"]
    candidate_manifest = artifacts / "candidate.manifest.json"
    loader_manifest = artifacts / "loader.manifest.json"
    candidate_manifest.write_text(
        json.dumps({"admitted_to_runner": True, "sha256": candidate_sha})
    )
    loader_manifest.write_text(
        json.dumps(
            {
                "admitted_to_runner": True,
                "sha256": loader_sha,
                "algorithm_sha256": candidate_sha,
                "selection": {"operation": "clean_dedup"},
                "profile_id": "unit-data-agent",
            }
        )
    )
    base = {
        "task": "spooky",
        "data_dir": "data/spooky",
        "metric": "logloss",
        "n_folds": 5,
        "seeds": [0, 1, 2],
        "fold_seed": 42,
        "fold_grouping": "normalized_text",
        "data_seed": 20260710,
        "data_seed_namespace": "spooky",
        "text_column": "text",
        "label_column": "author",
        "id_column": "id",
        "class_order": ["EAP", "HPL", "MWS"],
        "val_hash_file": "out/spooky_val.sha256",
        "bootstrap_resamples": 50,
        "columns": {
            "D0_baseline": {"op": "none"},
            "D1_clean": {"op": "clean_dedup"},
            "D3_concat": {"op": "within_author_concat", "pairs_frac": 0.5},
        },
    }
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump(base, sort_keys=False))
    return base_path, candidate, candidate_manifest, loader, loader_manifest


def test_product_spec_binds_exact_candidate_loader_and_data_realization(tmp_path: Path):
    inputs = write_inputs(tmp_path)
    spec = build_product_spec(*inputs, project_root=tmp_path)
    assert spec["task"] == "spooky_product"
    assert spec["data_seed_namespace"] == "spooky"
    assert spec["fold_grouping"] == "normalized_text"
    assert list(spec["rows"]) == ["aibuildai_v1_candidate"]
    assert list(spec["columns"]) == [
        "D0_baseline",
        "D1_clean",
        "D3_concat",
        "D_agent_sarvam",
    ]
    assert spec["before_seed_members"] == [0, 1, 2]
    assert spec["after_data_members"] == ["D0_baseline", "D1_clean", "D3_concat"]
    assert spec["rows"]["aibuildai_v1_candidate"]["params"]["sha256"] == spec[
        "product_artifacts"
    ]["aibuildai_candidate_sha256"]
    assert spec["columns"]["D_agent_sarvam"]["sha256"] == spec[
        "product_artifacts"
    ]["datamaster_loader_sha256"]
    assert spec["external_data_confirmed_legal"] is False


def test_product_spec_rejects_loader_bound_to_different_algorithm(tmp_path: Path):
    inputs = list(write_inputs(tmp_path))
    manifest_path = inputs[-1]
    manifest = json.loads(manifest_path.read_text())
    manifest["algorithm_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(FreezeError, match="not frozen against"):
        build_product_spec(*inputs, project_root=tmp_path)


def test_controlled_bridge_spec_cannot_be_labeled_aibuildai(tmp_path: Path):
    inputs = list(write_inputs(tmp_path))
    manifest_path = inputs[2]
    manifest = json.loads(manifest_path.read_text())
    manifest["artifact_role"] = "controlled_bridge_algorithm"
    manifest_path.write_text(json.dumps(manifest))
    spec = build_product_spec(*inputs, project_root=tmp_path)
    assert spec["task"] == "spooky_controlled_bridge"
    assert list(spec["rows"]) == ["controlled_bridge_tfidf_lr"]
    assert spec["rows"]["controlled_bridge_tfidf_lr"]["kind"] == "algorithm_plugin"
    assert spec["data_agent_column"] == "D_datamaster_tree"
    assert "D_datamaster_tree" in spec["columns"]
    assert "D_agent_sarvam" not in spec["columns"]
    assert spec["product_artifacts"]["algorithm_origin"] == "controlled_bridge_algorithm"
    assert spec["product_artifacts"]["aibuildai_candidate_sha256"] is None
    assert spec["product_artifacts"]["primary_aibuildai_outcome"] == "failed_no_candidate"


def test_product_spec_refuses_artifact_outside_repository(tmp_path: Path):
    inputs = list(write_inputs(tmp_path / "project"))
    (tmp_path / "different-root").mkdir()
    with pytest.raises(FreezeError, match="inside the pilot repository"):
        build_product_spec(*inputs, project_root=tmp_path / "different-root")
