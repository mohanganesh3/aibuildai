import io
import zipfile

import pytest

from scripts.acquire_uci_sms import AcquisitionError, parse_archive


def archive_for(lines: list[str]) -> bytes:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as bundle:
        bundle.writestr("SMSSpamCollection", "\n".join(lines) + "\n")
    return payload.getvalue()


def test_parse_archive_checks_expected_row_count() -> None:
    with pytest.raises(AcquisitionError, match="row-count mismatch"):
        parse_archive(archive_for(["ham\thello", "spam\twin now"]))


def test_parse_archive_rejects_conflicting_normalized_duplicates(monkeypatch) -> None:
    monkeypatch.setattr("scripts.acquire_uci_sms.EXPECTED_ROWS", 2)
    with pytest.raises(AcquisitionError, match="conflicting labels"):
        parse_archive(archive_for(["ham\tSame   Text", "spam\tsame text"]))


def test_parse_archive_accepts_complete_collection_shape(monkeypatch) -> None:
    monkeypatch.setattr("scripts.acquire_uci_sms.EXPECTED_ROWS", 3)
    records, audit = parse_archive(
        archive_for(["ham\thello", "spam\twin now", "ham\tsee you"])
    )
    assert [record["id"] for record in records] == [
        "uci_sms_00000",
        "uci_sms_00001",
        "uci_sms_00002",
    ]
    assert audit["class_counts"] == {"ham": 2, "spam": 1}
    assert audit["conflicting_duplicate_groups"] == 0
