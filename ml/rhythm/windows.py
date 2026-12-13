"""Turn beat times into RR windows and 1 Hz BPM windows.

A beat symbol is a MIT-BIH annotation that marks a QRS (or paced beat),
not a rhythm label. Normal rhythm for this wellness model is N, L, or R:
bundle-branch beats are regular in RR even though their shape is not.
"""

from __future__ import annotations

import numpy as np

BEAT_SYMBOLS = set("NLRAaJSVFejE/Qf")
NORMAL_SYMBOLS = frozenset({"N", "L", "R"})


def extract_rr_windows(
    beat_times,
    symbols: list[str],
    window: int = 24,
    stride: int = 12,
    normal_symbols: frozenset[str] = NORMAL_SYMBOLS,
    rr_min: float = 0.25,
    rr_max: float = 2.5,
    record_id: str = "",
) -> list[dict]:
    times = np.asarray(beat_times, dtype=np.float64)
    if len(times) != len(symbols):
        raise ValueError("beat times and symbols must have the same length")
    if len(times) < window + 1:
        return []
    rr = np.diff(times)
    windows = []
    last = len(rr) - window + 1
    for start in range(0, last, stride):
        segment = rr[start : start + window]
        if np.any((segment < rr_min) | (segment > rr_max)):
            continue
        beat_symbols = symbols[start : start + window + 1]
        is_normal = all(symbol in normal_symbols for symbol in beat_symbols)
        windows.append(
            {
                "values": segment.astype(np.float64).copy(),
                "normal": bool(is_normal),
                "t0": float(times[start]),
                "record_id": record_id,
            }
        )
    return windows


def bpm_1hz(beat_times, symbols: list[str], normal_symbols: frozenset[str] = NORMAL_SYMBOLS):
    """Instantaneous BPM held across each second (midpoint of the second)."""
    times = np.asarray(beat_times, dtype=np.float64)
    if len(times) < 2:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
    t0 = float(times[0])
    nsec = int(np.floor(float(times[-1]) - t0))
    if nsec <= 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
    bpm = np.full(nsec, np.nan, dtype=np.float64)
    normal = np.zeros(nsec, dtype=bool)
    for second in range(nsec):
        instant = t0 + second + 0.5
        index = int(np.searchsorted(times, instant, side="right") - 1)
        if index < 0 or index >= len(times) - 1:
            continue
        rr = float(times[index + 1] - times[index])
        if rr <= 0:
            continue
        bpm[second] = 60.0 / rr
        normal[second] = (
            symbols[index] in normal_symbols and symbols[index + 1] in normal_symbols
        )
    return bpm, normal


def extract_bpm_windows(
    beat_times,
    symbols: list[str],
    window: int = 30,
    stride: int = 15,
    normal_symbols: frozenset[str] = NORMAL_SYMBOLS,
    anomaly_normal_fraction: float = 0.85,
    record_id: str = "",
) -> list[dict]:
    bpm, normal = bpm_1hz(beat_times, symbols, normal_symbols)
    if len(bpm) < window:
        return []
    windows = []
    times = np.asarray(beat_times, dtype=np.float64)
    origin = float(times[0]) if len(times) else 0.0
    for start in range(0, len(bpm) - window + 1, stride):
        segment = bpm[start : start + window]
        if np.isnan(segment).any():
            continue
        fraction_normal = float(np.mean(normal[start : start + window]))
        if fraction_normal == 1.0:
            is_normal = True
        elif fraction_normal <= anomaly_normal_fraction:
            is_normal = False
        else:
            continue
        windows.append(
            {
                "values": segment.astype(np.float64).copy(),
                "normal": bool(is_normal),
                "t0": origin + start,
                "record_id": record_id,
            }
        )
    return windows
