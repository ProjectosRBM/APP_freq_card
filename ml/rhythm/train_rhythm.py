"""Train RR-window and BPM-window autoencoders for wellness monitoring.

The inputs are what BLE Heart Rate Measurement (0x2A37) can provide:
a window of RR intervals in seconds, or a 1 Hz BPM series when the device
does not send RR. Both models are one-class autoencoders trained on normal
sinus windows. Thresholds use mean + 2 standard deviations of validation
MAE so live alerts are conservative. mean+1 std is also stored.

If PhysioNet cannot supply enough MIT-BIH windows, the same code trains on
the synthetic fallback and records that in the metadata.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from ml.common.autoencoder import (
    assert_tflite_matches,
    build_autoencoder,
    dense_specs,
    dump_json,
    export_tflite,
    publish,
    reconstruction_mae,
)
from ml.common.metrics import confusion, safe_auroc
from ml.rhythm.open_records import load_open_records
from ml.rhythm.synthetic import synthetic_records
from ml.rhythm.windows import extract_bpm_windows, extract_rr_windows, stride_for

RR_WINDOW = 24
BPM_WINDOW = 30
SEED = 23


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _stack(windows: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not windows:
        return (
            np.zeros((0, 1), dtype=np.float64),
            np.zeros(0, dtype=bool),
            [],
        )
    values = np.stack([item["values"] for item in windows]).astype(np.float64)
    normal = np.asarray([item["normal"] for item in windows], dtype=bool)
    records = [item["record_id"] for item in windows]
    return values, normal, records


def _windows_for(record: dict, kind: str) -> list[dict]:
    times = record["beat_times"]
    if kind == "rr":
        stride = stride_for(max(0, len(times) - 1), RR_WINDOW)
        windows = extract_rr_windows(
            times,
            record["symbols"],
            window=RR_WINDOW,
            stride=stride,
            record_id=record["record_id"],
            rhythms=record.get("rhythms"),
        )
    else:
        duration = float(times[-1] - times[0]) if len(times) else 0.0
        stride = stride_for(int(duration), BPM_WINDOW)
        windows = extract_bpm_windows(
            times,
            record["symbols"],
            window=BPM_WINDOW,
            stride=stride,
            record_id=record["record_id"],
            rhythms=record.get("rhythms"),
        )
    for window in windows:
        if record.get("dataset") == "chf2db" and window["kind"] == "normal":
            window["kind"] = "chf"
            window["normal"] = False
        window["dataset"] = record.get("dataset", "")
        window["subject"] = record.get("subject", record["record_id"])
        window["split"] = record.get("split", "")
    return windows


def _collect_open(records: list[dict], kind: str) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Train/val come only from nsr2db. Headline test is held-out sinus versus AF."""
    buckets = {name: [] for name in ("train", "val", "test_normal", "test_anomaly")}
    groups: dict[str, list[dict]] = {}
    for record in records:
        for window in _windows_for(record, kind):
            groups.setdefault(f"{window['dataset']}|{window['kind']}", []).append(window)
            if window["split"] == "train" and window["kind"] == "normal":
                buckets["train"].append(window)
            elif window["split"] == "val" and window["kind"] == "normal":
                buckets["val"].append(window)
            elif window["dataset"] == "nsr2db" and window["split"] == "internal_test" and window["kind"] == "normal":
                buckets["test_normal"].append(window)
            elif window["dataset"] == "nsrdb" and window["kind"] == "normal":
                buckets["test_normal"].append(window)
            elif window["kind"] == "af" and window["dataset"] in {"afdb", "ltafdb"}:
                buckets["test_anomaly"].append(window)
    return buckets, groups


def _subsample(windows: list[dict], cap: int, rng: np.random.Generator) -> list[dict]:
    if len(windows) <= cap:
        return windows
    index = np.sort(rng.choice(len(windows), size=cap, replace=False))
    return [windows[int(i)] for i in index]


def _fit_global_scaler(values: np.ndarray) -> tuple[float, float]:
    lo = float(np.quantile(values, 0.01))
    hi = float(np.quantile(values, 0.99))
    if hi - lo < 1e-6:
        hi = lo + 1.0
    return lo, hi


def _scale(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _group_report(groups: dict[str, list[dict]], score_fn, threshold: float, normal_scores: np.ndarray) -> dict:
    report = {}
    for key, windows in sorted(groups.items()):
        values, _, records = _stack(windows)
        scores = score_fn(values)
        dataset, kind = key.split("|", 1)
        is_normal_group = kind == "normal"
        entry = {
            "dataset": dataset,
            "kind": kind,
            "n_windows": int(len(scores)),
            "n_subjects": len(set(windows[i]["subject"] for i in range(len(windows)))) if windows else 0,
            "mean_score": float(scores.mean()) if len(scores) else None,
        }
        if len(scores) == 0:
            report[key] = entry
            continue
        if is_normal_group:
            entry["specificity"] = float(np.mean(scores <= threshold))
        else:
            entry["sensitivity"] = float(np.mean(scores > threshold))
            if len(normal_scores):
                y = np.concatenate(
                    [np.zeros(len(normal_scores), dtype=bool), np.ones(len(scores), dtype=bool)]
                )
                both = np.concatenate([normal_scores, scores])
                entry["auroc_vs_heldout_normals"] = safe_auroc(y, both)
        # A subject is flagged when the mean of that subject's windows crosses the threshold.
        by_subject: dict[str, list[float]] = {}
        for window, score in zip(windows, scores):
            by_subject.setdefault(window["subject"], []).append(float(score))
        means = [float(np.mean(vals)) for vals in by_subject.values()]
        entry["subjects_mean_above_threshold"] = int(sum(value > threshold for value in means))
        entry["n_subjects_scored"] = len(means)
        report[key] = entry
    return report


def _train_one(
    name: str,
    buckets: dict[str, list[dict]],
    layer_sizes: list[int],
    activations: list[str],
    out_dir: Path,
    data_source: str,
    data_note: str,
    extra_groups: dict[str, list[dict]] | None = None,
) -> dict:
    import tensorflow as tf

    rng = np.random.default_rng(SEED)
    train_w = _subsample(buckets["train"], 8000, rng)
    val_w = _subsample(buckets["val"], 2000, rng)
    test_n = buckets["test_normal"]
    test_a = buckets["test_anomaly"]
    x_train, _, _ = _stack(train_w)
    x_val, _, _ = _stack(val_w)
    x_test_n, _, rec_n = _stack(test_n)
    x_test_a, _, rec_a = _stack(test_a)
    if len(x_train) < 32 or len(x_val) < 8:
        raise RuntimeError(f"{name}: not enough windows (train={len(x_train)} val={len(x_val)})")

    lo, hi = _fit_global_scaler(x_train)
    xs_train = _scale(x_train, lo, hi)
    xs_val = _scale(x_val, lo, hi)
    tf.keras.utils.set_random_seed(SEED)
    model = build_autoencoder(layer_sizes, activations)
    model.compile(optimizer="adam", loss="mae")
    history = model.fit(
        xs_train,
        xs_train,
        validation_data=(xs_val, xs_val),
        epochs=40,
        batch_size=64,
        shuffle=True,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=6,
                restore_best_weights=True,
            )
        ],
    )
    val_mae = reconstruction_mae(model, xs_val)
    thr_1 = float(val_mae.mean() + val_mae.std(ddof=1))
    thr_2 = float(val_mae.mean() + 2.0 * val_mae.std(ddof=1))

    def _scores(x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0, dtype=np.float64)
        return reconstruction_mae(model, _scale(x, lo, hi))

    score_n = _scores(x_test_n)
    score_a = _scores(x_test_a)
    y = np.concatenate([np.zeros(len(score_n), dtype=bool), np.ones(len(score_a), dtype=bool)])
    scores = np.concatenate([score_n, score_a])
    metrics_at = {}
    for label, threshold in (("mean_plus_1std", thr_1), ("mean_plus_2std", thr_2)):
        pred = scores > threshold
        metrics_at[label] = confusion(y, pred) if len(scores) else {}
        metrics_at[label]["threshold"] = threshold
    auroc = safe_auroc(y, scores) if len(scores) else None

    def _by_record(records: list[str], record_scores: np.ndarray, role: str) -> list[dict]:
        summary = []
        if len(records) == 0:
            return summary
        for record_id in sorted(set(records)):
            mask = np.asarray([item == record_id for item in records])
            part = record_scores[mask]
            summary.append(
                {
                    "record": record_id,
                    "role": role,
                    "n": int(mask.sum()),
                    "mean_score": float(part.mean()),
                    "fraction_above_deployed_threshold": float(np.mean(part > thr_2)),
                }
            )
        return summary

    tflite_name = f"{name}.tflite"
    tflite_path = out_dir / tflite_name
    export_tflite(model, tflite_path)
    probe = xs_val[: min(8, len(xs_val))]
    delta = assert_tflite_matches(model, tflite_path, probe)

    payload = {
        "schema": 1,
        "id": name,
        "kind": name,
        "window": int(layer_sizes[0]),
        "task": "wellness_reconstruction_score",
        "disclaimer_es": (
            "Puntaje de bienestar a partir de la frecuencia o los intervalos RR. "
            "No diagnostica arritmias ni sustituye atención médica."
        ),
        "data_source": data_source,
        "data_note": data_note,
        "seed": SEED,
        "architecture": {
            "type": "dense_autoencoder",
            "layer_sizes": layer_sizes,
            "activations": activations,
            "params": int(model.count_params()),
        },
        "layers": dense_specs(model),
        "scaler": {"kind": "global_minmax", "min": lo, "max": hi},
        "score": "mae",
        "anomaly_when": "score_gt_threshold",
        "threshold": thr_2,
        "threshold_mean_plus_std": thr_1,
        "threshold_rule": "deployed threshold is mean + 2 std of MAE on normal validation windows",
        "tflite": tflite_name,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    json_path = out_dir / f"{name}.json"
    dump_json(json_path, payload, pretty=False)
    report = {
        "model": name,
        "data_source": data_source,
        "params": int(model.count_params()),
        "epochs_ran": len(history.history["loss"]),
        "n_train": int(len(x_train)),
        "n_val": int(len(x_val)),
        "n_test_normal": int(len(x_test_n)),
        "n_test_anomaly": int(len(x_test_a)),
        "scaler": {"min": lo, "max": hi},
        "threshold_deployed_mean_plus_2std": thr_2,
        "threshold_mean_plus_1std": thr_1,
        "val_mae_mean": float(val_mae.mean()),
        "val_mae_std": float(val_mae.std(ddof=1)),
        "auroc": auroc,
        "operating_points": metrics_at,
        "records": _by_record(rec_n, score_n, "normal") + _by_record(rec_a, score_a, "anomaly"),
        "tflite_max_abs_delta": delta,
        "groups": _group_report(extra_groups or {}, _scores, thr_2, score_n),
        "window_dependence": (
            "Windows do not overlap inside a recording (stride is at least the "
            "window). Subject-level means are reported alongside window scores."
        ),
    }
    return {"report": report, "files": [json_path, tflite_path]}


def _collect_legacy_synthetic(records: list[dict], bpm: bool = False) -> dict[str, list[dict]]:
    buckets = {name: [] for name in ("train", "val", "test_normal", "test_anomaly")}
    kind = "bpm" if bpm else "rr"
    for record in records:
        packed = {
            **record,
            "dataset": record.get("dataset", "synthetic"),
            "subject": record.get("subject", record["record_id"]),
        }
        for window in _windows_for(packed, kind):
            split = record["split"]
            if split in ("train", "val", "test_normal") and window["kind"] == "normal":
                buckets[split].append(window)
            elif split == "test_anomaly" and window["kind"] != "normal":
                buckets["test_anomaly"].append(window)
    return buckets


def _enough(buckets: dict[str, list[dict]]) -> bool:
    return (
        len(buckets["train"]) >= 200
        and len(buckets["val"]) >= 40
        and len(buckets["test_normal"]) >= 40
        and len(buckets["test_anomaly"]) >= 40
    )


def train(root: Path | None = None, source: str = "auto", out_dir: Path | None = None) -> dict:
    root = root or _repo_root()
    out_dir = out_dir or (root / "ml" / "models")
    report_dir = root / "ml" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict] = []
    used = source
    note = ""
    records: list[dict] = []
    split_summary: dict = {}
    before = None
    previous_path = report_dir / "rhythm_metrics.json"
    if previous_path.exists():
        import json

        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        if previous.get("data_source") == "physionet_mitdb":
            dump_json(report_dir / "rhythm_metrics_mitdb_only.json", previous, pretty=True)
            before = {
                "data_source": previous["data_source"],
                "note": "Previous model trained and tested inside MIT-BIH only. Windows overlapped.",
                "rr_auroc": previous["rhythm_rr"].get("auroc"),
                "rr_sensitivity_mean_plus_2std": previous["rhythm_rr"]["operating_points"]["mean_plus_2std"].get("sensitivity"),
                "rr_specificity_mean_plus_2std": previous["rhythm_rr"]["operating_points"]["mean_plus_2std"].get("specificity"),
                "bpm_auroc": previous["rhythm_bpm"].get("auroc"),
                "bpm_sensitivity_mean_plus_2std": previous["rhythm_bpm"]["operating_points"]["mean_plus_2std"].get("sensitivity"),
                "bpm_specificity_mean_plus_2std": previous["rhythm_bpm"]["operating_points"]["mean_plus_2std"].get("specificity"),
            }
    if source in ("auto", "physionet"):
        try:
            records, failures, split_summary = load_open_records()
            rr_buckets, open_groups_rr = _collect_open(records, "rr")
            if not _enough(rr_buckets):
                raise RuntimeError(
                    "too few open-corpus windows: "
                    + ", ".join(f"{key}={len(value)}" for key, value in rr_buckets.items())
                )
            used = "physionet_odc_by_rr"
            note = (
                "Normal sinus windows for training and the validation threshold come only from "
                "nsr2db, split by subject. nsrdb is an external normal test. afdb and ltafdb are "
                "external AF tests. chf2db is an external CHF test. mitdb is an external ectopy test. "
                "No subject is in more than one split. All of these PhysioNet sets are ODC-By 1.0. "
                f"Failed records: {len(failures)}."
            )
        except Exception as exc:
            if source == "physionet":
                raise
            failures.append({"dataset": "*", "record": "*", "error": str(exc)})
            records = []
    open_groups_bpm: dict = {}
    if used == "physionet_odc_by_rr":
        bpm_buckets, open_groups_bpm = _collect_open(records, "bpm")
    else:
        open_groups_rr = {}
        if not records:
            records = synthetic_records(SEED)
            used = "synthetic_fallback"
            note = (
                "PhysioNet was unavailable or too small, so the exported model was trained on "
                "synthetic RR series. Metrics are not clinical performance. "
                f"Trigger: {failures[-1]['error'] if failures else 'source=synthetic'}."
            )
        rr_buckets = _collect_legacy_synthetic(records)
        bpm_buckets = _collect_legacy_synthetic(records, bpm=True)
    if not _enough(rr_buckets) or not _enough(bpm_buckets):
        raise RuntimeError(
            f"windows still too small after {used}: rr={ {k: len(v) for k, v in rr_buckets.items()} } "
            f"bpm={ {k: len(v) for k, v in bpm_buckets.items()} }"
        )

    rr = _train_one(
        "rhythm_rr",
        rr_buckets,
        [RR_WINDOW, 16, 8, 16, RR_WINDOW],
        ["relu", "relu", "relu", "sigmoid"],
        out_dir,
        used,
        note,
        extra_groups=open_groups_rr,
    )
    bpm = _train_one(
        "rhythm_bpm",
        bpm_buckets,
        [BPM_WINDOW, 16, 8, 16, BPM_WINDOW],
        ["relu", "relu", "relu", "sigmoid"],
        out_dir,
        used,
        note,
        extra_groups=open_groups_bpm,
    )
    report = {
        "data_source": used,
        "data_note": note,
        "nsr2db_subject_split": split_summary,
        "before_mitdb_only_model": before,
        "failures": failures,
        "rr_window_counts": {key: len(value) for key, value in rr_buckets.items()},
        "bpm_window_counts": {key: len(value) for key, value in bpm_buckets.items()},
        "rhythm_rr": rr["report"],
        "rhythm_bpm": bpm["report"],
        "limitations": [
            "BLE devices often report a smoothed BPM once per second, while training BPM is instantaneous heart rate held at 1 Hz.",
            "Windows inside one recording do not overlap, but they are still repeated measures from the same person.",
            "The model is a wellness screen, not a detector of a named arrhythmia.",
            "CHF sinus windows can look like healthy sinus; low sensitivity there is reported as-is.",
        ],
    }
    dump_json(report_dir / "rhythm_metrics.json", report, pretty=True)
    publish(rr["files"] + bpm["files"], root / "mobile" / "assets" / "models")
    rr_auc = rr["report"]["auroc"]
    bpm_auc = bpm["report"]["auroc"]
    print(f"Rhythm source={used} rr_auroc={rr_auc} bpm_auroc={bpm_auc}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("auto", "physionet", "synthetic"), default="auto")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    train(source=args.source, out_dir=args.out)


if __name__ == "__main__":
    main()
