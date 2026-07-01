"""Tests for Step 9: the inference Predictor (Keras path) and model resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common import load_config
from inference import Predictor, default_model_path
from preprocessing.features import frame_params


def test_default_model_path_missing(tmp_path):
    cfg = load_config()
    cfg.paths.output_dir = str(tmp_path / "empty")
    with pytest.raises(FileNotFoundError):
        default_model_path(cfg)


@pytest.mark.slow
def test_predictor_keras_path(tmp_path):
    from models import build_model

    cfg = load_config()
    cfg.paths.output_dir = str(tmp_path / "output")
    out = Path(cfg.paths.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    build_model(cfg).save(out / "model.keras")

    assert default_model_path(cfg) == out / "model.keras"

    predictor = Predictor(cfg, out / "model.keras")
    clip_n = frame_params(cfg).clip_samples
    # works on exact-length, short, and long windows
    for length in (clip_n, clip_n // 2, clip_n * 2):
        p = predictor.predict(np.zeros(length, np.float32))
        assert 0.0 <= p <= 1.0
