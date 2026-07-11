import numpy as np
import pandas as pd

from src.analyze_binary_replication import analyze_binary_replication


def test_binary_replication_retains_all_columns(monkeypatch) -> None:
    spec = {
        "task": "tiny",
        "primary_control_row": "tfidf_lr",
        "baseline_column": "D0_baseline",
        "control_columns": ["D0_baseline", "D1_clean"],
        "rows": {"tfidf_lr": {}},
        "columns": {"D0_baseline": {}, "D1_clean": {}},
        "seeds": [0, 1, 2],
        "bootstrap_resamples": 20,
        "data_seed": 7,
        "equivalence_margin_logloss": 0.01,
    }
    y = np.array([0, 0, 1, 1])
    d0 = np.array([[0.8, 0.2], [0.7, 0.3], [0.2, 0.8], [0.3, 0.7]])
    d1 = np.array([[0.82, 0.18], [0.72, 0.28], [0.18, 0.82], [0.28, 0.72]])
    arrays = {
        ("tfidf_lr", column, seed): values
        for column, values in [("D0_baseline", d0), ("D1_clean", d1)]
        for seed in [0, 1, 2]
    }
    results = pd.DataFrame(
        [
            {
                "row": "tfidf_lr",
                "col": column,
                "seed": seed,
                "model_cpu_s": 1.0,
                "prep_cpu_s": 0.1,
                "wall_s": 1.2,
            }
            for column in ["D0_baseline", "D1_clean"]
            for seed in [0, 1, 2]
        ]
    )
    monkeypatch.setattr(
        "src.analyze_binary_replication.make_figure",
        lambda *args, **kwargs: "out/tiny.png",
    )
    summary = analyze_binary_replication(spec, results, arrays, y)
    assert summary["columns"] == ["D0_baseline", "D1_clean"]
    assert set(summary["column_metrics"]) == {"D0_baseline", "D1_clean"}
    assert summary["analysis_role"].startswith("prospective_open")

