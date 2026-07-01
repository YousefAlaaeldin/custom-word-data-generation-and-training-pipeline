"""Unified predictor that runs either a Keras model or an INT8 TFLite model.

Given a waveform window it returns the wake probability in [0, 1], applying the
same feature frontend used in training. The TFLite path quantises/dequantises
using the model's own scale/zero-point so an INT8 ``.tflite`` behaves like the
float model (this is the path closest to on-device inference).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from preprocessing.audio_io import ms_to_samples
from preprocessing.features import FeatureExtractor, frame_params

__all__ = ["Predictor", "default_model_path"]


def default_model_path(cfg: Any) -> Path:
    """Pick a trained model from ``output/`` (Keras float preferred for fidelity)."""
    out = Path(cfg.paths.output_dir)
    for name in ("model.keras", "hey_zen_quantized.tflite", "hey_zen.tflite"):
        candidate = out / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No trained model in {out}. Run train.py (and export_tflite.py) first."
    )


class Predictor:
    def __init__(self, cfg: Any, model_path: str | Path) -> None:
        self.cfg = cfg
        self.extractor = FeatureExtractor(cfg)
        self.clip_n = frame_params(cfg).clip_samples
        self.model_path = Path(model_path)
        self.is_tflite = self.model_path.suffix == ".tflite"

        if self.is_tflite:
            import tensorflow as tf

            self.interp = tf.lite.Interpreter(model_path=str(self.model_path))
            self.interp.allocate_tensors()
            self.inp = self.interp.get_input_details()[0]
            self.out = self.interp.get_output_details()[0]
        else:
            from tensorflow import keras

            self.model = keras.models.load_model(str(self.model_path))

    def predict(self, waveform: np.ndarray) -> float:
        """Return P(wake) for a (clip-length) waveform window."""
        feat = self.extractor(np.asarray(waveform, dtype=np.float32))[None]  # (1,T,M,1)

        if not self.is_tflite:
            return float(self.model(feat, training=False).numpy().reshape(-1)[0])

        x = feat
        if np.issubdtype(self.inp["dtype"], np.integer):
            scale, zero_point = self.inp["quantization"]
            info = np.iinfo(self.inp["dtype"])
            x = np.clip(np.round(feat / scale + zero_point), info.min, info.max)
        x = x.astype(self.inp["dtype"])
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        y = self.interp.get_tensor(self.out["index"])
        if np.issubdtype(self.out["dtype"], np.integer):
            scale, zero_point = self.out["quantization"]
            y = (y.astype(np.float32) - zero_point) * scale
        return float(np.reshape(y, -1)[0])
