"""Dense autoencoder build, weight export, and TFLite conversion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def build_autoencoder(layer_sizes: list[int], activations: list[str]):
    if len(activations) != len(layer_sizes) - 1:
        raise ValueError("activations must match the dense layers")
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(layer_sizes[0],), name="window")
    x = inputs
    for units, activation in zip(layer_sizes[1:], activations):
        x = tf.keras.layers.Dense(units, activation=activation)(x)
    return tf.keras.Model(inputs, x)


def dense_specs(model) -> list[dict]:
    specs = []
    for layer in model.layers:
        weights = layer.get_weights()
        if len(weights) != 2:
            continue
        kernel, bias = weights
        activation = getattr(getattr(layer, "activation", None), "__name__", "linear")
        specs.append(
            {
                "activation": activation,
                "kernel": np.asarray(kernel, dtype=np.float64).tolist(),
                "bias": np.asarray(bias, dtype=np.float64).tolist(),
            }
        )
    return specs


def reconstruction_mae(model, scaled: np.ndarray) -> np.ndarray:
    pred = model.predict(scaled.astype(np.float32), verbose=0)
    return np.mean(np.abs(pred - scaled), axis=1)


def export_tflite(model, path: Path) -> None:
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    payload = converter.convert()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def tflite_reconstruct(path: Path, scaled: np.ndarray) -> np.ndarray:
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    rows = []
    for row in np.asarray(scaled, dtype=np.float32):
        interpreter.set_tensor(inp["index"], row.reshape(1, -1))
        interpreter.invoke()
        rows.append(interpreter.get_tensor(out["index"]).reshape(-1))
    return np.stack(rows)


def assert_tflite_matches(model, path: Path, scaled: np.ndarray, atol: float = 1e-4) -> float:
    keras_pred = model.predict(scaled.astype(np.float32), verbose=0)
    lite_pred = tflite_reconstruct(path, scaled)
    delta = float(np.max(np.abs(keras_pred - lite_pred)))
    if delta > atol:
        raise RuntimeError(f"TFLite diverges from Keras by {delta} (> {atol})")
    return delta


def dump_json(path: Path, payload: dict, pretty: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if pretty:
        text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    else:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_text(text + "\n", encoding="utf-8")


def publish(paths: list[Path], dest: Path) -> None:
    import shutil

    dest.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copy2(path, dest / path.name)
