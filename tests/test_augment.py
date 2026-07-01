"""Tests for Step 4: waveform augmentation transforms and the composer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common import load_config
from preprocessing.audio_io import save_wav_pcm16
from augmentation.augment import (
    WaveformAugmenter,
    add_noise,
    apply_gain,
    apply_reverb,
    match_noise_length,
    synthetic_rir,
    time_shift,
)


def test_apply_gain_scales_and_clips():
    audio = np.array([0.2, -0.4, 0.1], dtype=np.float32)
    assert np.allclose(apply_gain(audio, 2.0), [0.4, -0.8, 0.2])
    # gain that would exceed range is clipped
    assert np.max(np.abs(apply_gain(audio, 10.0))) <= 1.0


def test_time_shift_preserves_length_and_zero_fills():
    audio = np.arange(1, 11, dtype=np.float32)
    out = time_shift(audio, 3)
    assert out.shape == audio.shape
    assert np.all(out[:3] == 0)
    assert np.allclose(out[3:], audio[:7])
    # negative shift
    out_neg = time_shift(audio, -2)
    assert np.all(out_neg[-2:] == 0)
    assert np.allclose(out_neg[:8], audio[2:])


def test_match_noise_length():
    rng = np.random.default_rng(0)
    short = np.ones(10, dtype=np.float32)
    assert match_noise_length(short, 25, rng).shape[0] == 25  # tiled
    long = np.arange(100, dtype=np.float32)
    assert match_noise_length(long, 30, rng).shape[0] == 30   # cropped


def test_add_noise_hits_requested_snr():
    rng = np.random.default_rng(42)
    n = 16000
    clean = (0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / n)).astype(np.float32)
    noise = (0.1 * rng.standard_normal(n)).astype(np.float32)  # exactly length n
    snr_req = 10.0
    mixed = add_noise(clean, noise, snr_req, rng)
    added = mixed - clean  # the scaled noise (no clipping at these amplitudes)
    measured = 10 * np.log10(np.mean(clean ** 2) / np.mean(added ** 2))
    assert abs(measured - snr_req) < 0.5


def test_apply_reverb_preserves_length():
    rng = np.random.default_rng(1)
    audio = (0.5 * rng.standard_normal(16000)).astype(np.float32)
    rir = synthetic_rir(16000, rng)
    out = apply_reverb(audio, rir)
    assert out.shape == audio.shape
    assert np.max(np.abs(out)) <= 1.0 + 1e-6


def _cfg_with_noise(tmp_path: Path):
    cfg = load_config()
    cfg.paths._root = str(tmp_path)
    noise_dir = tmp_path / "noise"
    noise_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.noise_dir = str(noise_dir)
    rng = np.random.default_rng(0)
    save_wav_pcm16(noise_dir / "fan.wav",
                   (0.1 * rng.standard_normal(16000 * 2)).astype(np.float32), 16000)
    return cfg


def test_augmenter_runs_with_all_enabled(tmp_path: Path):
    cfg = _cfg_with_noise(tmp_path)
    cfg.augmentation.reverb.enabled = True  # exercise the synthetic-RIR path
    aug = WaveformAugmenter(cfg, rng=np.random.default_rng(0))
    audio = (0.3 * np.sin(2 * np.pi * 200 * np.arange(24000) / 16000)).astype(np.float32)
    out = aug(audio, rng=np.random.default_rng(7))
    assert out.shape == audio.shape
    assert out.dtype == np.float32
    assert np.max(np.abs(out)) <= 1.0 + 1e-6


def test_augmenter_disabled_is_identity(tmp_path: Path):
    cfg = _cfg_with_noise(tmp_path)
    cfg.augmentation.enabled = False
    aug = WaveformAugmenter(cfg)
    audio = (0.3 * np.sin(2 * np.pi * 200 * np.arange(24000) / 16000)).astype(np.float32)
    assert np.array_equal(aug(audio), audio)


def test_augmenter_varies_output(tmp_path: Path):
    """With augmentation on, two calls should generally differ."""
    cfg = _cfg_with_noise(tmp_path)
    cfg.augmentation.noise.prob = 1.0  # guarantee a transform fires
    aug = WaveformAugmenter(cfg)
    audio = (0.3 * np.sin(2 * np.pi * 200 * np.arange(24000) / 16000)).astype(np.float32)
    a = aug(audio, rng=np.random.default_rng(1))
    b = aug(audio, rng=np.random.default_rng(2))
    assert not np.array_equal(a, b)
