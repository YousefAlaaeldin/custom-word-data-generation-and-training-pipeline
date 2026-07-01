"""Tests for the waveform level-normalisation fix (train == live-mic levels)."""

from __future__ import annotations

import numpy as np

from common import load_config
from preprocessing.features import FeatureExtractor


def _sine(seconds=1.5, sr=16000, freq=440.0, amp=0.5):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_loud_and_quiet_give_same_features():
    """A loud and a quiet copy of the same sound normalise to the same features."""
    cfg = load_config()
    ext = FeatureExtractor(cfg)
    loud = ext(_sine(amp=0.9))
    quiet = ext(_sine(amp=0.06))  # peak 0.06 > norm_floor 0.02 -> gets normalised
    assert np.max(np.abs(loud - quiet)) < 1e-2


def test_below_floor_is_left_alone():
    """Near-silent input stays quiet (not blown up), so silence != speech."""
    cfg = load_config()
    ext = FeatureExtractor(cfg)
    tiny = ext(_sine(amp=0.004))  # peak < norm_floor -> NOT normalised
    loud = ext(_sine(amp=0.9))
    assert np.max(np.abs(tiny - loud)) > 0.5


def test_normalize_none_is_level_sensitive():
    cfg = load_config()
    cfg.features.normalize = "none"
    ext = FeatureExtractor(cfg)
    a = ext(_sine(amp=0.9))
    b = ext(_sine(amp=0.1))
    assert np.max(np.abs(a - b)) > 0.5
