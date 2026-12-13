"""Train the ECG5000 dense autoencoder and export TFLite plus metadata.

The architecture matches the notebooks: 140-32-16-8-16-32-140, ReLU hidden
layers, sigmoid output, MAE loss. The scaler is fit only on normal training
beats and is saved. The decision threshold is mean+std of MAE on a
validation slice of those normal beats, not on the test set.

The class-5 sensitivity bug in the notebooks (they scored class 5 with the
class-3 predictions) is not repeated here.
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
from ml.common.metrics import sensitivity_abnormal, specificity_normal
from ml.ecg.audit import CLASS_NAMES, audit_files, load_ucr_matrix

LAYER_SIZES = [140, 32, 16, 8, 16, 32, 140]
ACTIVATIONS = ["relu", "relu", "relu", "relu", "relu", "sigmoid"]
SEED = 23


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _scale_fit(train_normals: np.ndarray):
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(train_normals)
    return scaler


def _split_normals(normals: np.ndarray, seed: int, val_fraction: float = 0.2):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(normals))
    n_val = max(1, int(round(len(normals) * val_fraction)))
    if n_val >= len(normals):
        n_val = max(1, len(normals) // 5)
    val_idx = order[:n_val]
    train_idx = order[n_val:]
    return normals[train_idx], normals[val_idx]


def train(root: Path | None = None, out_dir: Path | None = None) -> dict:
    root = root or _repo_root()
    out_dir = out_dir or (root / "ml" / "models")
    report_dir = root / "ml" / "reports"
    ucr_train = root / "ECG5000" / "ECG5000_TRAIN.txt"
    ucr_test = root / "ECG5000" / "ECG5000_TEST.txt"
    audit = audit_files(
        root / "data" / "ECG5000_train.csv",
        root / "data" / "ECG5000_test.csv",
        ucr_train,
        ucr_test,
    )
    dump_json(report_dir / "ecg5000_audit.json", audit, pretty=True)

    train_matrix = load_ucr_matrix(ucr_train)
    test_matrix = load_ucr_matrix(ucr_test)
    train_normals = train_matrix[train_matrix[:, 0].astype(int) == 1, 1:]
    fit_normals, val_normals = _split_normals(train_normals, SEED)
    scaler = _scale_fit(fit_normals)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    model = build_autoencoder(LAYER_SIZES, ACTIVATIONS)
    model.compile(optimizer="adam", loss="mae")
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        )
    ]
    history = model.fit(
        scaler.transform(fit_normals),
        scaler.transform(fit_normals),
        validation_data=(scaler.transform(val_normals), scaler.transform(val_normals)),
        epochs=80,
        batch_size=32,
        shuffle=True,
        verbose=0,
        callbacks=callbacks,
    )
    val_mae = reconstruction_mae(model, scaler.transform(val_normals))
    threshold = float(val_mae.mean() + val_mae.std(ddof=1))
    # The notebooks tuned this on normal test beats. Reported only, not used.
    test_normals = test_matrix[test_matrix[:, 0].astype(int) == 1, 1:]
    test_normal_mae = reconstruction_mae(model, scaler.transform(test_normals))
    notebook_style_threshold = float(test_normal_mae.mean() + test_normal_mae.std(ddof=1))

    per_class = []
    pred_by_class: dict[int, np.ndarray] = {}
    for label in range(1, 6):
        rows = test_matrix[test_matrix[:, 0].astype(int) == label, 1:]
        mae = reconstruction_mae(model, scaler.transform(rows))
        pred_is_normal = mae < threshold
        pred_by_class[label] = pred_is_normal
        entry = {
            "label": label,
            "name": CLASS_NAMES[label],
            "n": int(len(rows)),
            "mae_mean": float(mae.mean()),
            "mae_std": float(mae.std(ddof=1)) if len(rows) > 1 else 0.0,
        }
        if label == 1:
            entry["specificity_percent"] = float(specificity_normal(pred_is_normal))
        else:
            entry["sensitivity_percent"] = float(sensitivity_abnormal(pred_is_normal))
        per_class.append(entry)

    buggy_class5 = float(sensitivity_abnormal(pred_by_class[3]))
    fixed_class5 = float(sensitivity_abnormal(pred_by_class[5]))

    y_anomaly = test_matrix[:, 0].astype(int) != 1
    all_mae = reconstruction_mae(model, scaler.transform(test_matrix[:, 1:]))
    from ml.common.metrics import safe_auroc

    auroc = safe_auroc(y_anomaly, all_mae)

    out_dir.mkdir(parents=True, exist_ok=True)
    tflite_path = out_dir / "ecg_autoencoder.tflite"
    export_tflite(model, tflite_path)
    probe = scaler.transform(val_normals[:8])
    tflite_delta = assert_tflite_matches(model, tflite_path, probe)

    model_json = {
        "schema": 1,
        "id": "ecg5000_autoencoder",
        "kind": "ecg_beat",
        "window": 140,
        "task": "wellness_reconstruction_score",
        "disclaimer_es": (
            "Puntaje de bienestar sobre un latido ya segmentado. "
            "No es un diagnóstico médico."
        ),
        "data_source": "ecg5000_ucr_official_split",
        "seed": SEED,
        "architecture": {
            "type": "dense_autoencoder",
            "layer_sizes": LAYER_SIZES,
            "activations": ACTIVATIONS,
            "params": int(model.count_params()),
        },
        "layers": dense_specs(model),
        "scaler": {
            "kind": "per_feature_minmax",
            "data_min": scaler.data_min_.astype(float).tolist(),
            "data_max": scaler.data_max_.astype(float).tolist(),
            "scale": scaler.scale_.astype(float).tolist(),
            "min": scaler.min_.astype(float).tolist(),
        },
        "score": "mae",
        "anomaly_when": "score_gt_threshold",
        "threshold": threshold,
        "threshold_rule": "mean + 1 std of MAE on held-out normal training beats",
        "tflite": "ecg_autoencoder.tflite",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    json_path = out_dir / "ecg_autoencoder.json"
    dump_json(json_path, model_json, pretty=False)

    report = {
        "model": "ecg_autoencoder",
        "params": int(model.count_params()),
        "epochs_ran": len(history.history["loss"]),
        "final_val_loss": float(history.history["val_loss"][-1]),
        "n_fit_normals": int(len(fit_normals)),
        "n_val_normals": int(len(val_normals)),
        "threshold": threshold,
        "val_mae_mean": float(val_mae.mean()),
        "val_mae_std": float(val_mae.std(ddof=1)),
        "notebook_style_threshold_on_test_normals_not_used": notebook_style_threshold,
        "test_auroc_normal_vs_rest": auroc,
        "per_class": per_class,
        "class5_sensitivity_percent": fixed_class5,
        "class5_sensitivity_if_notebook_bug_percent": buggy_class5,
        "tflite_max_abs_delta": tflite_delta,
        "audit_ref": "ml/reports/ecg5000_audit.json",
        "limitations": [
            "ECG5000 beats come from a single CHF recording (BIDMC chf07) and have no timing, so this model cannot estimate BPM.",
            "The official training split has only a few hundred normal beats; the network can overfit that slice.",
            "A score above the threshold is a wellness flag, not a diagnosis.",
        ],
    }
    dump_json(report_dir / "ecg_metrics.json", report, pretty=True)
    publish(
        [json_path, tflite_path],
        root / "mobile" / "assets" / "models",
    )
    print(
        f"ECG threshold={threshold:.4f} specificity={per_class[0].get('specificity_percent'):.1f}% "
        f"class5={fixed_class5:.1f}% (bug would report {buggy_class5:.1f}%) "
        f"auroc={auroc} tflite_delta={tflite_delta:.3e}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    train(out_dir=args.out)


if __name__ == "__main__":
    main()
