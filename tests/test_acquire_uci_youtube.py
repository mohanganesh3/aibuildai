from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pytest

from scripts import acquire_uci_youtube as acquire


def fixture_archive(
    *,
    bad_member: str | None = None,
    bad_class: bool = False,
    repeat_comment_id: bool = False,
) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for member, cfg in acquire.EXPECTED.items():
            if member == bad_member:
                continue
            text = io.StringIO(newline="")
            writer = csv.DictWriter(
                text,
                fieldnames=["COMMENT_ID", "AUTHOR", "DATE", "CONTENT", "CLASS"],
                lineterminator="\n",
            )
            writer.writeheader()
            serial = 0
            for label, count in (("0", int(cfg["ham"])), ("1", int(cfg["spam"]))):
                for _ in range(count):
                    emitted = "2" if bad_class and member.endswith("Psy.csv") and serial == 0 else label
                    writer.writerow(
                        {
                            "COMMENT_ID": (
                                f"{cfg['group']}-comment-0"
                                if repeat_comment_id
                                and member.endswith("Psy.csv")
                                and serial == 1
                                else f"{cfg['group']}-comment-{serial}"
                            ),
                            "AUTHOR": f"author-{serial}",
                            "DATE": "2014-01-01T00:00:00",
                            "CONTENT": f"{cfg['group']} distinct message {serial} label {label}",
                            "CLASS": emitted,
                        }
                    )
                    serial += 1
            bundle.writestr(f"YouTube-Spam-Collection-v1/{member}", text.getvalue())
    return output.getvalue()


def test_archive_is_strictly_normalized_and_grouped(tmp_path: Path):
    archive = fixture_archive()
    records, audit = acquire.parse_archive(archive)
    assert len(records) == acquire.EXPECTED_TOTAL
    assert audit["class_counts"] == {"ham": 951, "spam": 1005}
    assert set(audit["video_counts"]) == {
        "psy", "katyperry", "lmfao", "eminem", "shakira"
    }
    assert len({record["id"] for record in records}) == len(records)
    assert all(record["id"].split(":", 1)[0] == record["video"] for record in records)

    manifest = acquire.acquire(tmp_path, archive)
    assert manifest["raw_row_count"] == acquire.EXPECTED_TOTAL
    assert manifest["canonical_row_count"] == acquire.EXPECTED_TOTAL
    assert manifest["canonical_class_counts"] == {"ham": 951, "spam": 1005}
    assert (tmp_path / "source.zip").read_bytes() == archive
    assert manifest["train_csv_sha256"] == acquire.sha256_bytes(
        (tmp_path / "train.csv").read_bytes()
    )
    assert (tmp_path / "test.csv").read_text() == "id,text\n"


def test_archive_rejects_missing_member_and_invalid_class():
    with pytest.raises(acquire.AcquisitionError, match="member mismatch"):
        acquire.parse_archive(fixture_archive(bad_member="Youtube05-Shakira.csv"))
    with pytest.raises(acquire.AcquisitionError, match="invalid row"):
        acquire.parse_archive(fixture_archive(bad_class=True))


def test_repeated_source_comment_id_is_audited_but_composite_identity_remains_unique():
    records, audit = acquire.parse_archive(fixture_archive(repeat_comment_id=True))
    assert len({record["id"] for record in records}) == len(records)
    psy = audit["members"]["Youtube01-Psy.csv"]
    assert psy["duplicate_comment_id_groups"] == 1
    assert psy["duplicate_comment_id_rows"] == 1
    assert psy["duplicate_comment_id_text_disagreement_groups"] == 1
    assert psy["duplicate_comment_id_label_disagreement_groups"] == 0
