"""ECG5000 duplicate and train/test leakage audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np

CLASS_NAMES = {
    1: "normal",
    2: "r_on_t_pvc",
    3: "pvc",
    4: "supraventricular",
    5: "unclassified",
}


def load_csv_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1)


def load_ucr_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path)


def _rounded(matrix: np.ndarray, decimals: int) -> np.ndarray:
    return np.round(np.asarray(matrix, dtype=np.float64), decimals)


def uniqueness(matrix: np.ndarray, decimals: int = 6) -> dict[str, int]:
    rounded = _rounded(matrix, decimals)
    _, counts = np.unique(rounded, axis=0, return_counts=True)
    unique = int(counts.size)
    rows = int(rounded.shape[0])
    return {
        "rows": rows,
        "unique": unique,
        "extra_copies": rows - unique,
    }


def overlap_count(left: np.ndarray, right: np.ndarray, decimals: int = 6) -> int:
    left_keys = {row.tobytes() for row in _rounded(left, decimals)}
    right_keys = {row.tobytes() for row in _rounded(right, decimals)}
    return len(left_keys & right_keys)


def class_counts(labels: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(labels.astype(int), return_counts=True)
    return {CLASS_NAMES.get(int(v), str(int(v))): int(c) for v, c in zip(values, counts)}


def numeric_alignment(csv_rows: np.ndarray, ucr_rows: np.ndarray) -> dict[str, float | int]:
    """How closely unique CSV rows match some official UCR row.

    The CSV export is rounded, so this is a nearest-neighbor check on the
    140 samples, not a byte-identity check.
    """
    from sklearn.neighbors import NearestNeighbors

    _, csv_index = np.unique(_rounded(csv_rows, 6), axis=0, return_index=True)
    csv_unique = csv_rows[np.sort(csv_index)]
    _, ucr_index = np.unique(_rounded(ucr_rows, 6), axis=0, return_index=True)
    ucr_unique = ucr_rows[np.sort(ucr_index)]
    nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
    nn.fit(ucr_unique[:, 1:])
    distances, indices = nn.kneighbors(csv_unique[:, 1:], return_distance=True)
    dist = distances[:, 0]
    matched = ucr_unique[indices[:, 0]]
    label_agree = csv_unique[:, 0].astype(int) == matched[:, 0].astype(int)
    return {
        "csv_unique": int(csv_unique.shape[0]),
        "ucr_unique": int(ucr_unique.shape[0]),
        "median_l2": float(np.median(dist)),
        "p99_l2": float(np.quantile(dist, 0.99)),
        "max_l2": float(np.max(dist)),
        "fraction_l2_below_1e-3": float(np.mean(dist < 1e-3)),
        "fraction_same_label_among_close": float(np.mean(label_agree[dist < 1e-3]))
        if np.any(dist < 1e-3)
        else 0.0,
    }


def audit_files(
    csv_train: Path,
    csv_test: Path,
    ucr_train: Path,
    ucr_test: Path,
) -> dict:
    csv_tr = load_csv_matrix(csv_train)
    csv_te = load_csv_matrix(csv_test)
    ucr_tr = load_ucr_matrix(ucr_train)
    ucr_te = load_ucr_matrix(ucr_test)
    csv_all = np.vstack([csv_tr, csv_te])
    ucr_all = np.vstack([ucr_tr, ucr_te])
    return {
        "csv_train": {
            **uniqueness(csv_tr),
            "classes": class_counts(csv_tr[:, 0]),
            "path": str(csv_train),
        },
        "csv_test": {
            **uniqueness(csv_te),
            "classes": class_counts(csv_te[:, 0]),
            "path": str(csv_test),
        },
        "csv_train_test_overlap_unique_rows": overlap_count(csv_tr, csv_te),
        "csv_union_unique": uniqueness(csv_all)["unique"],
        "ucr_train": {
            **uniqueness(ucr_tr),
            "classes": class_counts(ucr_tr[:, 0]),
            "path": str(ucr_train),
        },
        "ucr_test": {
            **uniqueness(ucr_te),
            "classes": class_counts(ucr_te[:, 0]),
            "path": str(ucr_test),
        },
        "ucr_train_test_overlap_unique_rows": overlap_count(ucr_tr, ucr_te),
        "ucr_union_unique": uniqueness(ucr_all)["unique"],
        "csv_vs_ucr_alignment": numeric_alignment(csv_all, ucr_all),
        "training_split": "official_ucr",
        "note": (
            "The CSV split duplicates beats and shares unique rows between "
            "train and test. The published ECG model is trained on the official "
            "UCR split (ECG5000_TRAIN.txt / ECG5000_TEST.txt), which does not overlap."
        ),
    }
