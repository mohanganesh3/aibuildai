from __future__ import annotations

from pathlib import Path

import numpy as np

from src.integration_contract import build_candidate_model, inspect_plugin


def test_controlled_bridge_is_contract_valid_and_deterministic():
    plugin = (
        Path(__file__).parents[1]
        / "artifacts/frozen/controlled_bridge_tfidf_lr.py"
    )
    report = inspect_plugin(
        plugin,
        artifact_kind="algorithm",
        required_function="build_model",
    )
    texts = [
        "raven chamber midnight",
        "raven shadow midnight",
        "cosmic ancient horror",
        "cosmic nameless horror",
        "creature spark life",
        "creature lonely life",
    ]
    labels = np.asarray([0, 0, 1, 1, 2, 2])
    first = build_candidate_model(
        plugin, report["sha256"], seed=7, threads=1
    ).fit(texts, labels)
    second = build_candidate_model(
        plugin, report["sha256"], seed=7, threads=1
    ).fit(texts, labels)
    first_probability = first.predict_proba(texts)
    second_probability = second.predict_proba(texts)
    assert np.isfinite(first_probability).all()
    np.testing.assert_allclose(first_probability.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(first_probability, second_probability, atol=1e-12)
