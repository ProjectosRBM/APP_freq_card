"""Physiologically shaped RR series used when PhysioNet cannot be downloaded.

These series are a fallback so the pipeline still exports a model. They are
not a substitute for a clinical evaluation, and the metadata says so.
"""

from __future__ import annotations

import numpy as np


def _times_from_rr(rr: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(rr)])


def synthesize_series(kind: str, n_intervals: int, rng: np.random.Generator):
    """Return beat times and MIT-BIH-like symbols for one synthetic record."""
    if kind == "normal":
        phase = rng.uniform(0, 2 * np.pi)
        base = rng.uniform(0.78, 0.95)
        index = np.arange(n_intervals)
        rr = base + 0.035 * np.sin(2 * np.pi * index / 4.6 + phase)
        rr = rr + rng.normal(0, 0.012, n_intervals)
        rr = np.clip(rr, 0.55, 1.25)
        symbols = ["N"] * (n_intervals + 1)
    elif kind == "ectopy":
        rr = np.full(n_intervals, 0.86) + rng.normal(0, 0.012, n_intervals)
        symbols = ["N"] * (n_intervals + 1)
        for beat in range(10, n_intervals - 1, 11):
            rr[beat] = 0.46
            symbols[beat + 1] = "V"
            rr[beat + 1] = 1.12
        rr = np.clip(rr, 0.3, 1.6)
    elif kind == "af":
        # Irregular RR. Symbols are atrial premature-like so windows are not
        # labeled as normal sinus.
        rr = rng.uniform(0.38, 1.15, n_intervals)
        symbols = ["A"] * (n_intervals + 1)
    else:
        raise ValueError(f"unknown synthetic kind {kind}")
    return _times_from_rr(rr.astype(np.float64)), symbols


def synthetic_records(seed: int = 23) -> list[dict]:
    rng = np.random.default_rng(seed)
    plan = (
        [("train", "normal", f"syn-train-{i}") for i in range(8)]
        + [("val", "normal", f"syn-val-{i}") for i in range(2)]
        + [("test_normal", "normal", f"syn-test-n-{i}") for i in range(2)]
        + [("test_anomaly", "ectopy", f"syn-ectopy-{i}") for i in range(3)]
        + [("test_anomaly", "af", f"syn-af-{i}") for i in range(3)]
    )
    records = []
    for split, kind, record_id in plan:
        times, symbols = synthesize_series(kind, 360, rng)
        records.append(
            {
                "record_id": record_id,
                "split": split,
                "beat_times": times,
                "symbols": symbols,
            }
        )
    return records
