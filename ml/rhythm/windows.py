"""Turn beat times into RR windows and 1 Hz BPM windows.

A beat symbol is a MIT-BIH annotation that marks a QRS (or paced beat),
not a rhythm label. Normal rhythm for this wellness model is N, L, or R:
bundle-branch beats are regular in RR even though their shape is not.
"""

from __future__ import annotations

import numpy as np

BEAT_SYMBOLS = set("NLRAaJSVFejE/Qf")
NORMAL_SYMBOLS = frozenset({"N", "L", "R"})
AF_RHYTHMS = frozenset({"AFIB", "AFL"})
VENT_SYMBOLS = frozenset({"V", "E", "F"})
SVE_SYMBOLS = frozenset({"A", "a", "J", "S"})


def classify_window(symbols, rhythms, mean_bpm: float) -> str:
    """Label one window. Rate cuts are wellness bands, not clinical definitions."""
    rhythm_list = list(rhythms) if rhythms is not None else ["N"] * len(symbols)
    if rhythm_list and sum(item in AF_RHYTHMS for item in rhythm_list) / len(rhythm_list) >= 0.5:
        return "af"
    if any(symbol in VENT_SYMBOLS for symbol in symbols) or any(item == "VT" for item in rhythm_list):
        return "ectopy"
    if any(symbol in SVE_SYMBOLS for symbol in symbols):
        return "sve"
    if any(symbol in {"/", "Q", "f"} for symbol in symbols):
        return "other"
    if mean_bpm < 50:
        return "brady"
    if mean_bpm > 100:
        return "tachy"
    return "normal"


def stride_for(n_items: int, window: int, target: int = 160) -> int:
    """Non-overlapping stride, about `target` windows when the recording is long."""
    if n_items <= window:
        return window
    return int(max(window, (n_items - window) // target))


def extract_rr_windows(
    beat_times,
    symbols: list[str],
    window: int = 24,
    stride: int = 12,
    normal_symbols: frozenset[str] = NORMAL_SYMBOLS,
    rr_min: float = 0.25,
    rr_max: float = 2.5,
    record_id: str = "",
    rhythms: list[str] | None = None,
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
        beat_rhythms = None if rhythms is None else rhythms[start : start + window + 1]
        kind = classify_window(beat_symbols, beat_rhythms, 60.0 / float(np.mean(segment)))
        # Symbol-only callers (and the original tests) treat N/L/R as normal.
        if rhythms is None and kind == "normal":
            kind = "normal" if all(symbol in normal_symbols for symbol in beat_symbols) else "other"
        windows.append(
            {
                "values": segment.astype(np.float64).copy(),
                "normal": kind == "normal",
                "kind": kind,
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
    mids = t0 + np.arange(nsec) + 0.5
    index = np.searchsorted(times, mids, side="right") - 1
    valid = (index >= 0) & (index < len(times) - 1)
    clipped = np.clip(index, 0, len(times) - 2)
    rr = times[clipped + 1] - times[clipped]
    ok = valid & (rr > 0)
    bpm = np.full(nsec, np.nan, dtype=np.float64)
    bpm[ok] = 60.0 / rr[ok]
    symbol_array = np.asarray(symbols, dtype=object)
    left = symbol_array[clipped]
    right = symbol_array[clipped + 1]
    left_ok = np.fromiter((item in normal_symbols for item in left), dtype=bool, count=nsec)
    right_ok = np.fromiter((item in normal_symbols for item in right), dtype=bool, count=nsec)
    normal = ok & left_ok & right_ok
    return bpm, normal


def extract_bpm_windows(
    beat_times,
    symbols: list[str],
    window: int = 30,
    stride: int = 15,
    normal_symbols: frozenset[str] = NORMAL_SYMBOLS,
    anomaly_normal_fraction: float = 0.85,
    record_id: str = "",
    rhythms: list[str] | None = None,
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
            symbol_normal = True
        elif fraction_normal <= anomaly_normal_fraction:
            symbol_normal = False
        else:
            continue
        t_start = origin + start
        t_end = t_start + window
        i0 = int(np.searchsorted(times, t_start, side="left"))
        i1 = int(np.searchsorted(times, t_end, side="left"))
        beat_symbols = symbols[i0:i1] or symbols[max(0, i0 - 1) : i0 or 1]
        beat_rhythms = None if rhythms is None else (rhythms[i0:i1] or rhythms[max(0, i0 - 1) : i0 or 1])
        kind = classify_window(beat_symbols, beat_rhythms, float(np.mean(segment)))
        if rhythms is None:
            kind = "normal" if symbol_normal else ("ectopy" if kind == "ectopy" else "other")
        windows.append(
            {
                "values": segment.astype(np.float64).copy(),
                "normal": kind == "normal",
                "kind": kind,
                "t0": t_start,
                "record_id": record_id,
            }
        )
    return windows
