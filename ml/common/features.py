"""HRV features from RR intervals, in seconds.

SDNN uses the sample standard deviation (ddof=1). RMSSD is the square root
of the mean squared successive difference. pNN50 is the percentage of
successive differences whose absolute value is greater than 50 ms.
"""

from __future__ import annotations

import math


def _as_floats(rr_seconds: list[float]) -> list[float]:
    values = [float(v) for v in rr_seconds]
    if any(v <= 0 or math.isnan(v) or math.isinf(v) for v in values):
        raise ValueError("RR intervals must be finite and positive")
    return values


def mean_rr(rr_seconds: list[float]) -> float | None:
    values = _as_floats(rr_seconds)
    if not values:
        return None
    return sum(values) / len(values)


def sdnn(rr_seconds: list[float]) -> float | None:
    values = _as_floats(rr_seconds)
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var)


def rmssd(rr_seconds: list[float]) -> float | None:
    values = _as_floats(rr_seconds)
    if len(values) < 2:
        return None
    diffs = [values[i] - values[i - 1] for i in range(1, len(values))]
    return math.sqrt(sum(d * d for d in diffs) / len(diffs))


def pnn50(rr_seconds: list[float]) -> float | None:
    values = _as_floats(rr_seconds)
    if len(values) < 2:
        return None
    diffs = [abs(values[i] - values[i - 1]) for i in range(1, len(values))]
    return 100.0 * sum(1 for d in diffs if d > 0.050) / len(diffs)


def mean_bpm(rr_seconds: list[float]) -> float | None:
    values = _as_floats(rr_seconds)
    if not values:
        return None
    return sum(60.0 / v for v in values) / len(values)


def hrv_features(rr_seconds: list[float]) -> dict[str, float | None]:
    return {
        "mean_rr_s": mean_rr(rr_seconds),
        "sdnn_s": sdnn(rr_seconds),
        "rmssd_s": rmssd(rr_seconds),
        "rmssd_ms": None if rmssd(rr_seconds) is None else rmssd(rr_seconds) * 1000.0,
        "pnn50": pnn50(rr_seconds),
        "mean_bpm": mean_bpm(rr_seconds),
    }
