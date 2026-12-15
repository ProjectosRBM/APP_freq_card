import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "ml" / "models"


def _cases():
    return [
        ("ecg_autoencoder", 140),
        ("rhythm_rr", 24),
        ("rhythm_bpm", 30),
    ]


@pytest.mark.parametrize("name,width", _cases())
def test_tflite_matches_exported_weights(name, width):
    json_path = MODELS / f"{name}.json"
    tflite_path = MODELS / f"{name}.tflite"
    if not json_path.exists() or not tflite_path.exists():
        pytest.skip("model export is not present; run the training scripts")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    from ml.common.autoencoder import assert_tflite_matches, build_autoencoder

    sizes = payload["architecture"]["layer_sizes"]
    activations = payload["architecture"]["activations"]
    model = build_autoencoder(sizes, activations)
    weights = []
    for layer in model.layers:
        if len(layer.get_weights()) == 2:
            weights.append(layer)
    assert len(weights) == len(payload["layers"])
    for layer, spec in zip(weights, payload["layers"]):
        layer.set_weights(
            [
                np.asarray(spec["kernel"], dtype=np.float32),
                np.asarray(spec["bias"], dtype=np.float32),
            ]
        )
    rng = np.random.default_rng(0)
    probe = rng.random((4, width)).astype(np.float32)
    delta = assert_tflite_matches(model, tflite_path, probe, atol=1e-4)
    assert delta <= 1e-4
    assert payload["threshold"] > 0
    assert payload["scaler"]["kind"] in {"global_minmax", "per_feature_minmax"}
