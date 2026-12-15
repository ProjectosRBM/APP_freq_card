"""Download MIT-BIH Arrhythmia annotations and build beat series.

Only annotation files are required (RR comes from beat times). Waveforms
are not downloaded.
"""

from __future__ import annotations

import socket

import numpy as np

from ml.rhythm.windows import BEAT_SYMBOLS

# Patient-wise split. Paced records are intentionally absent.
TRAIN_RECORDS = ["100", "101", "103", "105", "112", "113", "115", "117", "122"]
VAL_RECORDS = ["116", "121", "123"]
TEST_NORMAL_RECORDS = ["220", "230", "234"]
TEST_ANOMALY_RECORDS = [
    "106",
    "119",
    "200",
    "203",
    "208",
    "210",
    "213",
    "214",
    "219",
    "221",
    "223",
    "228",
    "233",
]


def _read_annotation(record: str):
    import wfdb

    path = f"physionet://mitdb/latest/{record}.atr"
    if hasattr(wfdb, "read_annotations"):
        try:
            return wfdb.read_annotations(path)
        except Exception:
            pass
    return wfdb.rdann(record, "atr", pn_dir="mitdb")


def beats_from_annotation(annotation) -> tuple[np.ndarray, list[str]]:
    fs = float(annotation.fs)
    times: list[float] = []
    symbols: list[str] = []
    for sample, symbol in zip(annotation.sample, annotation.symbol):
        if symbol not in BEAT_SYMBOLS:
            continue
        times.append(float(sample) / fs)
        symbols.append(str(symbol))
    return np.asarray(times, dtype=np.float64), symbols


def load_mitdb(timeout_s: float = 60.0) -> tuple[list[dict], list[dict]]:
    """Return (records, failures). Each record has split, id, times, symbols."""
    socket.setdefaulttimeout(timeout_s)
    groups = (
        ("train", TRAIN_RECORDS),
        ("val", VAL_RECORDS),
        ("test_normal", TEST_NORMAL_RECORDS),
        ("test_anomaly", TEST_ANOMALY_RECORDS),
    )
    records: list[dict] = []
    failures: list[dict] = []
    for split, names in groups:
        for name in names:
            try:
                annotation = _read_annotation(name)
                times, symbols = beats_from_annotation(annotation)
                if len(times) < 30:
                    raise RuntimeError(f"only {len(times)} beats")
                records.append(
                    {
                        "record_id": f"mitdb-{name}",
                        "split": split,
                        "beat_times": times,
                        "symbols": symbols,
                    }
                )
            except Exception as exc:  # network or parse errors stay in the report
                failures.append({"record": name, "split": split, "error": str(exc)})
    return records, failures
