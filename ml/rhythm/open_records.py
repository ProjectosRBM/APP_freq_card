"""Load open RR/BPM corpora from PhysioNet.

Every database included here is under the Open Data Commons Attribution
License v1.0 (commercial use allowed with attribution). Only annotation
files are read. Waveforms are not downloaded.

One recording is one subject in these corpora. Splits never share a subject.
nsr2db is the only normal-sinus pool used for training and for the
validation threshold. nsrdb, afdb, ltafdb, chf2db and mitdb are held out
entirely.
"""

from __future__ import annotations

import socket
import urllib.request

import numpy as np

from ml.rhythm.windows import BEAT_SYMBOLS

VERSION = "1.0.0"


def _records(dataset: str) -> list[str]:
    url = f"https://physionet.org/files/{dataset}/{VERSION}/RECORDS"
    request = urllib.request.Request(url, headers={"User-Agent": "pulso-training/1.0"})
    text = urllib.request.urlopen(request, timeout=40).read().decode()
    return [line.strip() for line in text.splitlines() if line.strip()]


def _annotation(dataset: str, name: str, suffix: str):
    import wfdb

    path = f"physionet://{dataset}/{VERSION}/{name}.{suffix}"
    return wfdb.read_annotations(path)


def _normalize_rhythm(note: str) -> str | None:
    raw = (note or "").replace("\x00", "").strip()
    token = raw.strip("()").upper()
    if "AFIB" in token:
        return "AFIB"
    if "AFL" in token:
        return "AFL"
    if token in {"N", "NSR"}:
        return "N"
    if "VT" in token:
        return "VT"
    return None


def beats_from_annotation(annotation) -> tuple[np.ndarray, list[str], list[str]]:
    """Beat times, symbols, and the rhythm in force at each beat."""
    current = "N"
    times: list[float] = []
    symbols: list[str] = []
    rhythms: list[str] = []
    fs = float(annotation.fs)
    auxes = annotation.aux_note if annotation.aux_note is not None else [""] * len(annotation.sample)
    for sample, symbol, aux in zip(annotation.sample, annotation.symbol, auxes):
        if symbol == "+":
            label = _normalize_rhythm(aux or "")
            if label:
                current = label
            continue
        if symbol not in BEAT_SYMBOLS:
            continue
        times.append(float(sample) / fs)
        symbols.append(str(symbol))
        rhythms.append(current)
    return np.asarray(times, dtype=np.float64), symbols, rhythms


def _rhythm_changes(annotation) -> list[tuple[float, str]]:
    fs = float(annotation.fs)
    changes: list[tuple[float, str]] = []
    auxes = annotation.aux_note if annotation.aux_note is not None else [""] * len(annotation.sample)
    for sample, symbol, aux in zip(annotation.sample, annotation.symbol, auxes):
        if symbol != "+":
            continue
        label = _normalize_rhythm(aux or "")
        if label:
            changes.append((float(sample) / fs, label))
    return changes


def _rhythm_at(instant: float, changes: list[tuple[float, str]], default: str = "N") -> str:
    current = default
    for when, label in changes:
        if when <= instant + 1e-6:
            current = label
        else:
            break
    return current


def _split_nsr2db(names: list[str], seed: int = 23) -> dict[str, str]:
    ordered = sorted(names)
    rng = np.random.default_rng(seed)
    shuffled = [ordered[int(i)] for i in rng.permutation(len(ordered))]
    n_val = max(4, int(round(0.15 * len(shuffled))))
    n_test = max(4, int(round(0.15 * len(shuffled))))
    roles = {}
    for name in shuffled[:n_val]:
        roles[name] = "val"
    for name in shuffled[n_val : n_val + n_test]:
        roles[name] = "internal_test"
    for name in shuffled[n_val + n_test :]:
        roles[name] = "train"
    return roles


def _pack(dataset: str, name: str, split: str, role: str, times, symbols, rhythms) -> dict:
    return {
        "record_id": f"{dataset}-{name}",
        "dataset": dataset,
        "subject": name,
        "split": split,
        "role": role,
        "beat_times": times,
        "symbols": symbols,
        "rhythms": rhythms,
    }


def load_open_records(timeout_s: float = 45.0) -> tuple[list[dict], list[dict], dict]:
    """Return records, failures, and the subject split used for nsr2db."""
    socket.setdefaulttimeout(timeout_s)
    failures: list[dict] = []
    records: list[dict] = []

    nsr_names = _records("nsr2db")
    nsr_roles = _split_nsr2db(nsr_names)
    plan = [("nsr2db", name, nsr_roles[name], "normal_pool", "ecg") for name in nsr_names]
    plan += [("nsrdb", name, "external", "external_normal", "atr") for name in _records("nsrdb")]
    plan += [("chf2db", name, "external", "external_chf", "ecg") for name in _records("chf2db")]
    plan += [("mitdb", name, "external", "external_ectopy", "atr") for name in _records("mitdb")]
    plan += [("ltafdb", name, "external", "external_af", "atr") for name in _records("ltafdb")]

    for dataset, name, split, role, suffix in plan:
        try:
            annotation = _annotation(dataset, name, suffix)
            times, symbols, rhythms = beats_from_annotation(annotation)
            if len(times) < 30:
                raise RuntimeError(f"only {len(times)} beats")
            records.append(_pack(dataset, name, split, role, times, symbols, rhythms))
            print(f"  {dataset}/{name} beats={len(times)} split={split}", flush=True)
        except Exception as exc:
            failures.append({"dataset": dataset, "record": name, "error": str(exc)})
            print(f"  FAIL {dataset}/{name}: {exc}", flush=True)

    for name in _records("afdb"):
        try:
            qrs = _annotation("afdb", name, "qrs")
            atr = _annotation("afdb", name, "atr")
            times, symbols, _rhythms = beats_from_annotation(qrs)
            changes = _rhythm_changes(atr)
            rhythms = [_rhythm_at(float(instant), changes) for instant in times]
            if len(times) < 30:
                raise RuntimeError(f"only {len(times)} beats")
            records.append(_pack("afdb", name, "external", "external_af", times, symbols, rhythms))
            print(f"  afdb/{name} beats={len(times)} rhythms={sorted(set(rhythms))}", flush=True)
        except Exception as exc:
            failures.append({"dataset": "afdb", "record": name, "error": str(exc)})
            print(f"  FAIL afdb/{name}: {exc}", flush=True)

    split_summary = {
        "train": sorted(name for name, role in nsr_roles.items() if role == "train"),
        "val": sorted(name for name, role in nsr_roles.items() if role == "val"),
        "internal_test": sorted(name for name, role in nsr_roles.items() if role == "internal_test"),
        "seed": 23,
        "rule": "one nsr2db recording per subject; 15% val, 15% internal test, rest train",
    }
    return records, failures, split_summary
