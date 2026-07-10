from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import run_grid
from src.integration_contract import (
    ContractViolation,
    apply_loader_plugin,
    audit_separated_datamaster_artifacts,
    build_candidate_model,
    inspect_plugin,
    sha256_file,
)


ALGORITHM = """\
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

def build_model(seed, threads):
    return make_pipeline(
        TfidfVectorizer(max_features=200),
        LogisticRegression(random_state=seed, max_iter=200),
    )
"""


LOADER = """\
def transform_training_rows(rows, rng):
    order = rng.permutation(len(rows))
    return [rows[int(index)] for index in order]
"""


def base_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "original_id": ["a0", "a1", "b0", "b1"],
            "text": ["alpha zero", "alpha one", "beta zero", "beta one"],
            "label": ["A", "A", "B", "B"],
            "source": ["original"] * 4,
            "parent_ids": ["a0", "a1", "b0", "b1"],
        }
    )


def test_aibuildai_algorithm_plugin_is_hash_pinned_and_executable(tmp_path: Path):
    plugin = tmp_path / "candidate.py"
    plugin.write_text(ALGORITHM)
    digest = sha256_file(plugin)
    report = inspect_plugin(
        plugin,
        artifact_kind="algorithm",
        required_function="build_model",
        expected_sha256=digest,
    )
    assert report["artifact_kind"] == "algorithm"
    model = build_candidate_model(plugin, digest, seed=9, threads=1)
    model.fit(["alpha text", "beta text", "alpha words", "beta words"], [0, 1, 0, 1])
    prediction = model.predict_proba(["alpha example"])
    assert prediction.shape == (1, 2)
    assert np.isclose(prediction.sum(), 1.0)

    with pytest.raises(ContractViolation, match="hash mismatch"):
        build_candidate_model(plugin, "0" * 64, seed=9, threads=1)


def test_plugins_reject_io_and_model_drift(tmp_path: Path):
    bad_algorithm = tmp_path / "bad_algorithm.py"
    bad_algorithm.write_text(
        "def build_model(seed, threads):\n"
        "    payload = open('train.csv').read()\n"
        "    return payload\n"
    )
    with pytest.raises(ContractViolation, match="denied"):
        inspect_plugin(
            bad_algorithm,
            artifact_kind="algorithm",
            required_function="build_model",
        )

    bad_loader = tmp_path / "bad_loader.py"
    bad_loader.write_text(
        "from sklearn.linear_model import LogisticRegression\n"
        "def transform_training_rows(rows, rng):\n"
        "    model = LogisticRegression()\n"
        "    return rows\n"
    )
    with pytest.raises(ContractViolation, match="allowlist|model"):
        inspect_plugin(
            bad_loader,
            artifact_kind="loader",
            required_function="transform_training_rows",
        )


def test_datamaster_loader_runs_twice_and_preserves_training_ancestry(tmp_path: Path):
    plugin = tmp_path / "loader.py"
    plugin.write_text(LOADER)
    digest = sha256_file(plugin)
    first = apply_loader_plugin(
        base_frame(), plugin, digest, data_seed=44, max_output_multiplier=1.0
    )
    second = apply_loader_plugin(
        base_frame(), plugin, digest, data_seed=44, max_output_multiplier=1.0
    )
    pd.testing.assert_frame_equal(first, second)
    assert sorted(first["original_id"]) == ["a0", "a1", "b0", "b1"]
    run_grid.validate_training_ancestry(
        first, {"a0", "a1", "b0", "b1"}, {"validation-only"}
    )


def test_loader_contract_rejects_label_change_and_unknown_parent(tmp_path: Path):
    plugin = tmp_path / "malformed_loader.py"
    plugin.write_text(
        "def transform_training_rows(rows, rng):\n"
        "    rows[0]['label'] = 'B'\n"
        "    return rows\n"
    )
    with pytest.raises(ContractViolation, match="cannot change"):
        apply_loader_plugin(base_frame(), plugin, sha256_file(plugin), data_seed=1)

    plugin.write_text(
        "def transform_training_rows(rows, rng):\n"
        "    return rows + [{'original_id': 's0', 'text': 'new', 'label': 'A', "
        "'source': 'synthetic', 'parent_ids': 'validation-only'}]\n"
    )
    with pytest.raises(ContractViolation, match="unknown training parent"):
        apply_loader_plugin(base_frame(), plugin, sha256_file(plugin), data_seed=1)


def test_runner_accepts_only_hash_pinned_algorithm_and_loader_plugins(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    algorithm = tmp_path / "candidate.py"
    loader = tmp_path / "loader.py"
    algorithm.write_text(ALGORITHM)
    loader.write_text(LOADER)
    model = run_grid.build_model(
        "aibuildai_plugin",
        {"path": str(algorithm), "sha256": sha256_file(algorithm)},
        seed=3,
        threads=1,
    )
    assert callable(model.fit)

    spec = {"task": "contract", "data_seed": 5}
    column = {
        "op": "datamaster_loader_plugin",
        "path": str(loader),
        "sha256": sha256_file(loader),
        "max_output_multiplier": 1.0,
    }
    state, state_hash = run_grid.build_training_state(
        base_frame(), "D_agent", column, spec, 0, None
    )
    assert len(state) == 4
    assert len(state_hash) == 64


def test_separated_artifact_audit_detects_algorithm_change_and_loader_model_code(tmp_path: Path):
    frozen = tmp_path / "frozen_template.py"
    node = tmp_path / "node_template.py"
    loader = tmp_path / "node_loader.py"
    frozen.write_text("ALGORITHM = 'fixed'\n")
    node.write_text(frozen.read_text())
    loader.write_text(
        "class MyDataLoader:\n"
        "    def transform(self, rows):\n"
        "        return rows\n"
    )
    report = audit_separated_datamaster_artifacts(frozen, node, loader)
    assert report["template_unchanged"]
    assert not report["admitted_to_runner"]

    node.write_text("ALGORITHM = 'changed'\n")
    with pytest.raises(ContractViolation, match="changed the frozen algorithm"):
        audit_separated_datamaster_artifacts(frozen, node, loader)

    node.write_text(frozen.read_text())
    loader.write_text(
        "from sklearn.linear_model import LogisticRegression\n"
        "class MyDataLoader: pass\n"
    )
    with pytest.raises(ContractViolation, match="algorithm module"):
        audit_separated_datamaster_artifacts(frozen, node, loader)
