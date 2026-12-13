from pathlib import Path

from ml.ecg.audit import audit_files

ROOT = Path(__file__).resolve().parents[2]


def test_csv_split_duplicates_and_leaks_official_split_does_not():
    report = audit_files(
        ROOT / "data" / "ECG5000_train.csv",
        ROOT / "data" / "ECG5000_test.csv",
        ROOT / "ECG5000" / "ECG5000_TRAIN.txt",
        ROOT / "ECG5000" / "ECG5000_TEST.txt",
    )
    assert report["csv_train"]["rows"] == 7600
    assert report["csv_train"]["extra_copies"] > 0
    assert report["csv_test"]["rows"] == 1900
    assert report["csv_train_test_overlap_unique_rows"] > 1000
    assert report["csv_union_unique"] == 5000
    assert report["ucr_train"]["rows"] == 500
    assert report["ucr_test"]["rows"] == 4500
    assert report["ucr_train"]["extra_copies"] == 0
    assert report["ucr_test"]["extra_copies"] == 0
    assert report["ucr_train_test_overlap_unique_rows"] == 0
    assert report["ucr_union_unique"] == 5000
