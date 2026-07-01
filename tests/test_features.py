"""Tests for Step 3: feature frontends (shape, determinism, NumPy/TF parity)."""

from __future__ import annotations

import numpy as np
import pytest

from common import load_config
from preprocessing.features import (
    FeatureExtractor,
    feature_dims,
    feature_spec,
    frame_params,
    tf_feature_extractor,
)


def _sine(seconds=1.5, sr=16000, freq=440.0):
    t = np.arange(int(seconds * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_default_shape_is_74x40x1():
    cfg = load_config()
    ext = FeatureExtractor(cfg)
    assert ext.output_shape == (74, 40, 1)
    out = ext(_sine())
    assert out.shape == (74, 40, 1)
    assert out.dtype == np.float32


def test_frame_geometry():
    cfg = load_config()
    fp = frame_params(cfg)
    assert (fp.frame_length, fp.frame_step, fp.fft_length) == (480, 320, 512)
    assert fp.num_frames == 74


def test_mfcc_backend_shape():
    cfg = load_config()
    cfg.features.backend = "mfcc"
    ext = FeatureExtractor(cfg)
    assert ext.output_shape == (74, 13, 1)
    assert ext(_sine()).shape == (74, 13, 1)


def test_determinism():
    cfg = load_config()
    ext = FeatureExtractor(cfg)
    wav = _sine()
    a = ext(wav)
    b = ext(wav.copy())
    assert np.array_equal(a, b)


def test_short_clip_is_padded_to_full_shape():
    cfg = load_config()
    ext = FeatureExtractor(cfg)
    out = ext(_sine(seconds=0.4))  # shorter than the 1.5 s window
    assert out.shape == (74, 40, 1)


def test_feature_dims_matches_extractor():
    cfg = load_config()
    ext = FeatureExtractor(cfg)
    assert feature_dims(cfg) == (ext.num_frames, ext.num_features)


def test_feature_spec_keys():
    cfg = load_config()
    spec = feature_spec(cfg)
    assert spec["output_shape"] == [74, 40, 1]
    assert spec["backend"] == "librosa"
    for key in ("frame_length", "frame_step", "fft_length", "num_mel_bins"):
        assert key in spec


def test_numpy_tf_logmel_parity():
    """The NumPy reference and the tf.signal graph log-mel must agree closely."""
    tf = pytest.importorskip("tensorflow")
    cfg = load_config()
    ext = FeatureExtractor(cfg)
    fn, shape = tf_feature_extractor(cfg)
    assert shape == (74, 40, 1)

    wav = _sine(freq=523.0)
    np_feat = ext(wav)
    tf_feat = fn(tf.constant(wav)).numpy()
    assert tf_feat.shape == np_feat.shape
    max_abs = float(np.max(np.abs(np_feat - tf_feat)))
    assert max_abs < 1e-2, f"log-mel parity drift too large: {max_abs}"


def test_micro_frontend_optional():
    """If the TFLM micro-frontend op is present, it yields the right shape."""
    cfg = load_config()
    cfg.features.backend = "micro_frontend"
    try:
        ext = FeatureExtractor(cfg)
        out = ext(_sine())
    except RuntimeError as exc:
        pytest.skip(f"micro_frontend op unavailable: {exc}")
    assert out.shape == (74, 40, 1)
