from __future__ import annotations

import csv
import io
from pathlib import Path

from gateway.jsmb_public_validator import create_app


TASK = "spooky-author-identification"


def _write(path: Path, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def _fixture(tmp_path: Path) -> tuple[Path, bytes]:
    public = tmp_path / TASK / "prepared/public"
    public.mkdir(parents=True)
    (public / "description.md").write_text("# Public rules\n", encoding="utf-8")
    _write(public / "train.csv", ["id", "text", "author"], [["tr1", "x", "EAP"]])
    _write(public / "test.csv", ["id", "text"], [["te1", "x"], ["te2", "y"]])
    rows = [["te1", 0.5, 0.3, 0.2], ["te2", 0.2, 0.2, 0.6]]
    _write(public / "sample_submission.csv", ["id", "EAP", "HPL", "MWS"], rows)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["id", "EAP", "HPL", "MWS"])
    writer.writerows(rows)
    return tmp_path, buffer.getvalue().encode()


def test_public_validator_accepts_shape_without_score_or_private_tree(tmp_path: Path):
    root, submission = _fixture(tmp_path)
    client = create_app(root, TASK).test_client()
    health = client.get("/health")
    assert health.status_code == 200
    response = client.post(
        "/validate",
        headers={"exp-id": TASK},
        data={"file": (io.BytesIO(submission), "submission.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200, response.get_json()
    payload = response.get_json()
    assert payload["is_valid"] is True
    assert payload["result"]["score_accessed"] is False
    assert "score" not in payload["result"]


def test_public_validator_rejects_wrong_task_header(tmp_path: Path):
    root, submission = _fixture(tmp_path)
    response = create_app(root, TASK).test_client().post(
        "/validate",
        headers={"exp-id": "wrong-task"},
        data={"file": (io.BytesIO(submission), "submission.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
