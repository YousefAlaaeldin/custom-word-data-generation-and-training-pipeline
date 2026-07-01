"""Waveform I/O and primitive transforms.

Shared by data generation, preprocessing, and the live mic test. This module is
intentionally feature-free: the log-mel/MFCC frontends are layered on top in
``preprocessing/features.py`` (Step 3). It is introduced in Step 2 because
dataset generation already needs to write normalised 16 kHz mono PCM-16 clips.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import numpy as np
import soundfile as sf

try:  # librosa is a hard dependency, but guard so import errors are legible
    import librosa

    _HAVE_LIBROSA = True
except Exception:  # pragma: no cover
    _HAVE_LIBROSA = False

__all__ = [
    "load_audio",
    "to_mono",
    "resample",
    "peak_normalize",
    "rms_normalize",
    "trim_silence",
    "fix_length",
    "save_wav_pcm16",
    "ms_to_samples",
]

FixMode = Literal["center", "random", "start"]


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Collapse a (frames, channels) array to mono. 1-D input is returned as-is."""
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        return a
    return a.mean(axis=1).astype(np.float32)


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample a mono float32 signal to ``target_sr``."""
    a = np.asarray(audio, dtype=np.float32)
    if orig_sr == target_sr:
        return a
    if not _HAVE_LIBROSA:  # pragma: no cover
        raise RuntimeError("librosa is required for resampling")
    return librosa.resample(a, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def load_audio(
    path: str | Path, target_sr: Optional[int] = None, mono: bool = True
) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 in [-1, 1].

    Returns ``(audio, sample_rate)``. Optionally downmixes to mono and resamples.
    """
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if mono:
        audio = to_mono(audio)
    if target_sr is not None and sr != target_sr:
        audio = resample(audio, sr, target_sr)
        sr = target_sr
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def peak_normalize(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Scale so the maximum absolute sample equals ``peak`` (no-op on silence)."""
    a = np.asarray(audio, dtype=np.float32)
    m = float(np.max(np.abs(a))) if a.size else 0.0
    if m > 1e-9:
        a = a * (peak / m)
    return a.astype(np.float32)


def rms_normalize(
    audio: np.ndarray, target_dbfs: float = -20.0, max_gain_db: float = 20.0
) -> np.ndarray:
    """Normalise to a target RMS level (dBFS), bounded by ``max_gain_db``."""
    a = np.asarray(audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0
    if rms < 1e-9:
        return a
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = min(target_rms / rms, 10.0 ** (max_gain_db / 20.0))
    return (a * gain).astype(np.float32)


def trim_silence(audio: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    """Trim leading/trailing silence. Falls back to the input if trimming empties it."""
    a = np.asarray(audio, dtype=np.float32)
    if not _HAVE_LIBROSA or a.size == 0:
        return a
    trimmed, _ = librosa.effects.trim(a, top_db=top_db)
    return trimmed.astype(np.float32) if trimmed.size else a


def fix_length(
    audio: np.ndarray,
    length: int,
    mode: FixMode = "center",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Pad or crop ``audio`` to exactly ``length`` samples.

    ``mode`` controls placement when padding/cropping: ``center`` (default),
    ``random`` (data-augmentation offset), or ``start``.
    """
    a = np.asarray(audio, dtype=np.float32)
    rng = rng if rng is not None else np.random.default_rng()
    n = a.shape[0]

    if n >= length:
        if mode == "random":
            start = int(rng.integers(0, n - length + 1))
        elif mode == "start":
            start = 0
        else:
            start = (n - length) // 2
        return a[start : start + length]

    pad = length - n
    if mode == "random":
        left = int(rng.integers(0, pad + 1))
    elif mode == "start":
        left = 0
    else:
        left = pad // 2
    right = pad - left
    return np.pad(a, (left, right)).astype(np.float32)


def save_wav_pcm16(path: str | Path, audio: np.ndarray, sr: int) -> Path:
    """Write a mono signal as 16-bit PCM WAV, clipping to [-1, 1]."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    a = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    sf.write(str(p), a, int(sr), subtype="PCM_16")
    return p


def ms_to_samples(ms: float, sr: int) -> int:
    """Convert milliseconds to a whole number of samples at ``sr``."""
    return int(round(float(ms) * int(sr) / 1000.0))
