"""Waveform-domain data augmentation, applied on the fly during training.

Transforms (all configured in ``cfg.augmentation`` and individually toggled):
  * **noise**      — mix a random clip from ``dataset/noise/`` at a random SNR
  * **time_shift** — shift by a random offset within +/- ``max_ms`` (zero-filled)
  * **volume**     — random linear gain
  * **reverb**     — convolve with a room impulse response (pyroomacoustics if
                     installed, otherwise a lightweight synthetic RIR)

The module-level functions are pure and unit-tested; :class:`WaveformAugmenter`
composes them probabilistically and is thread-safe (each call uses its own RNG
and noise loads are locked), so it can be wrapped with ``tf.numpy_function`` in a
parallel ``tf.data`` pipeline via :func:`tf_augment_fn`.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from common.logging_utils import get_logger
from common.paths import iter_audio_files
from preprocessing.audio_io import load_audio, ms_to_samples

log = get_logger("augment")

__all__ = [
    "match_noise_length",
    "add_noise",
    "time_shift",
    "apply_gain",
    "synthetic_rir",
    "apply_reverb",
    "WaveformAugmenter",
    "tf_augment_fn",
]


# --------------------------------------------------------------------------- #
# Pure transforms
# --------------------------------------------------------------------------- #
def match_noise_length(noise: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return exactly ``n`` samples of ``noise`` (random crop, or tiled if short)."""
    noise = np.asarray(noise, dtype=np.float32)
    m = noise.shape[0]
    if m == 0:
        return np.zeros(n, dtype=np.float32)
    if m >= n:
        start = int(rng.integers(0, m - n + 1))
        return noise[start : start + n]
    reps = int(np.ceil(n / m))
    tiled = np.tile(noise, reps)
    start = int(rng.integers(0, tiled.shape[0] - n + 1))
    return tiled[start : start + n]


def add_noise(
    audio: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    """Mix ``noise`` into ``audio`` at the requested signal-to-noise ratio (dB)."""
    audio = np.asarray(audio, dtype=np.float32)
    noise = match_noise_length(noise, audio.shape[0], rng)
    noise_power = float(np.mean(noise ** 2))
    if noise_power < 1e-10:
        return audio
    signal_power = float(np.mean(audio ** 2))
    if signal_power < 1e-10:
        # (near-)silent clip: add noise at a low absolute RMS instead of by SNR
        scale = 0.05 / np.sqrt(noise_power)
    else:
        scale = np.sqrt(signal_power / (noise_power * (10.0 ** (snr_db / 10.0))))
    return np.clip(audio + scale * noise, -1.0, 1.0).astype(np.float32)


def time_shift(audio: np.ndarray, shift: int) -> np.ndarray:
    """Shift by ``shift`` samples (positive = later), zero-filling the gap."""
    audio = np.asarray(audio, dtype=np.float32)
    n = audio.shape[0]
    out = np.zeros(n, dtype=np.float32)
    if shift > 0:
        out[shift:] = audio[: n - shift]
    elif shift < 0:
        out[: n + shift] = audio[-shift:]
    else:
        out[:] = audio
    return out


def apply_gain(audio: np.ndarray, gain: float) -> np.ndarray:
    """Apply linear gain and clip to [-1, 1]."""
    return np.clip(np.asarray(audio, dtype=np.float32) * float(gain), -1.0, 1.0)


def synthetic_rir(
    sr: int, rng: np.random.Generator, max_ms: float = 200.0, n_taps: int = 6
) -> np.ndarray:
    """A cheap decaying-reflection room impulse response (pyroomacoustics-free)."""
    length = max(1, ms_to_samples(max_ms, sr))
    rir = np.zeros(length, dtype=np.float32)
    rir[0] = 1.0  # direct path
    for _ in range(n_taps):
        t = int(rng.integers(1, length))
        rir[t] += float(rng.uniform(-0.5, 0.5)) * np.exp(-3.0 * t / length)
    return rir


def apply_reverb(audio: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Convolve with an RIR, keep the original length, and tame the peak."""
    from scipy.signal import fftconvolve

    audio = np.asarray(audio, dtype=np.float32)
    wet = fftconvolve(audio, np.asarray(rir, dtype=np.float32))[: audio.shape[0]]
    peak = float(np.max(np.abs(wet))) if wet.size else 0.0
    if peak > 1.0:
        wet = wet / peak
    return wet.astype(np.float32)


# --------------------------------------------------------------------------- #
# Composed augmenter
# --------------------------------------------------------------------------- #
class WaveformAugmenter:
    """Probabilistically compose the configured transforms on a waveform."""

    def __init__(self, cfg: Any, rng: Optional[np.random.Generator] = None) -> None:
        self.cfg = cfg
        self.aug = cfg.augmentation
        self.sr = int(cfg.audio.sample_rate)
        self._default_rng = rng if rng is not None else np.random.default_rng(
            int(cfg.get("seed", 1337))
        )
        self.noise_paths = list(iter_audio_files(cfg.paths.noise_dir))
        self._noise_cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

        self.rirs: list[np.ndarray] = []
        if bool(self.aug.reverb.enabled):
            self.rirs = self._build_rirs()

        if bool(self.aug.enabled):
            log.info("Augmenter: noise=%s (%d files), shift=%s, volume=%s, reverb=%s",
                     bool(self.aug.noise.enabled), len(self.noise_paths),
                     bool(self.aug.time_shift.enabled), bool(self.aug.volume.enabled),
                     bool(self.aug.reverb.enabled))
            if self.aug.noise.enabled and not self.noise_paths:
                log.warning("Noise augmentation on, but %s has no audio; noise will be skipped.",
                            cfg.paths.noise_dir)

    def _build_rirs(self, count: int = 8) -> list[np.ndarray]:
        rng = self._default_rng
        try:  # nicer RIRs when pyroomacoustics is available
            import pyroomacoustics as pra  # noqa: F401

            log.info("Reverb: using pyroomacoustics for impulse responses.")
            return self._pyroom_rirs(count, rng)
        except Exception:
            log.info("Reverb: pyroomacoustics not found; using synthetic RIRs.")
            return [synthetic_rir(self.sr, rng) for _ in range(count)]

    def _pyroom_rirs(self, count: int, rng: np.random.Generator) -> list[np.ndarray]:
        import pyroomacoustics as pra

        lo, hi = self.aug.reverb.room_scale
        rirs: list[np.ndarray] = []
        for _ in range(count):
            dim = [float(rng.uniform(2.5, 6.0)) for _ in range(3)]
            absorption = float(np.interp(rng.uniform(lo, hi), [0, 1], [0.7, 0.1]))
            room = pra.ShoeBox(dim, fs=self.sr, max_order=8,
                               materials=pra.Material(absorption))
            room.add_source([d / 2 for d in dim])
            room.add_microphone([d / 3 for d in dim])
            room.compute_rir()
            rirs.append(np.asarray(room.rir[0][0], dtype=np.float32))
        return rirs

    def _load_noise(self, path: str) -> np.ndarray:
        with self._lock:
            cached = self._noise_cache.get(path)
            if cached is None:
                cached, _ = load_audio(path, target_sr=self.sr, mono=True)
                self._noise_cache[path] = cached
            return cached

    def _random_noise(self, n: int, rng: np.random.Generator) -> np.ndarray:
        path = str(self.noise_paths[int(rng.integers(0, len(self.noise_paths)))])
        return match_noise_length(self._load_noise(path), n, rng)

    def __call__(
        self, audio: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        # A fresh RNG per call (when none supplied) keeps parallel tf.data workers
        # race-free while still varied.
        rng = rng if rng is not None else np.random.default_rng()
        a = np.asarray(audio, dtype=np.float32)
        if not bool(self.aug.enabled):
            return a

        n = self.aug.noise
        if n.enabled and self.noise_paths and rng.random() < float(n.prob):
            snr = float(rng.uniform(*n.snr_db))
            a = add_noise(a, self._random_noise(a.shape[0], rng), snr, rng)

        ts = self.aug.time_shift
        if ts.enabled and rng.random() < float(ts.prob):
            max_s = ms_to_samples(ts.max_ms, self.sr)
            a = time_shift(a, int(rng.integers(-max_s, max_s + 1)))

        vol = self.aug.volume
        if vol.enabled and rng.random() < float(vol.prob):
            a = apply_gain(a, float(rng.uniform(*vol.gain)))

        rev = self.aug.reverb
        if rev.enabled and self.rirs and rng.random() < float(rev.prob):
            a = apply_reverb(a, self.rirs[int(rng.integers(0, len(self.rirs)))])

        return a.astype(np.float32)


def tf_augment_fn(cfg: Any) -> Callable:
    """Wrap :class:`WaveformAugmenter` as a ``tf.data``-friendly map function.

    Returns ``fn(waveform_tensor) -> waveform_tensor`` (same shape/length).
    """
    import tensorflow as tf

    augmenter = WaveformAugmenter(cfg)

    def _np_augment(x: np.ndarray) -> np.ndarray:
        return augmenter(np.asarray(x, dtype=np.float32)).astype(np.float32)

    def fn(waveform: "tf.Tensor") -> "tf.Tensor":
        out = tf.numpy_function(_np_augment, [waveform], tf.float32, name="augment")
        out.set_shape(waveform.shape)
        return out

    return fn
