"""Feature frontends: configurable log-mel / MFCC / TFLM micro-frontend.

Two implementations share one set of parameters so training and inference see the
same features:

* :class:`FeatureExtractor` — NumPy/librosa reference, used for feature caching
  (``preprocess.py``), evaluation, and the live mic test.
* :func:`tf_feature_extractor` — a ``tf.signal`` graph version used inside the
  training ``tf.data`` pipeline (fast, augmentation-friendly).

The two log-mel paths are built to match (periodic Hann window, HTK mel scale,
un-normalised filterbank) and a unit test asserts they agree.

Frame geometry (defaults): 16 kHz, 30 ms window (480), 20 ms step (320),
FFT 512, 40 mel bins, 1.5 s clip -> 74 frames -> feature shape ``(74, 40, 1)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from common.logging_utils import get_logger
from preprocessing.audio_io import fix_length, ms_to_samples

try:
    import librosa

    _HAVE_LIBROSA = True
except Exception:  # pragma: no cover
    _HAVE_LIBROSA = False

log = get_logger("features")

__all__ = [
    "FrameParams",
    "frame_params",
    "feature_dims",
    "FeatureExtractor",
    "tf_feature_extractor",
    "feature_spec",
]


# --------------------------------------------------------------------------- #
# Frame geometry
# --------------------------------------------------------------------------- #
def _next_pow2(n: int) -> int:
    return 1 << int(math.ceil(math.log2(max(1, n))))


@dataclass(frozen=True)
class FrameParams:
    sample_rate: int
    frame_length: int
    frame_step: int
    fft_length: int
    num_frames: int
    clip_samples: int


def frame_params(cfg: Any) -> FrameParams:
    sr = int(cfg.audio.sample_rate)
    clip = ms_to_samples(cfg.audio.clip_duration_ms, sr)
    frame_length = ms_to_samples(cfg.features.window_size_ms, sr)
    frame_step = ms_to_samples(cfg.features.window_step_ms, sr)
    fft_length = _next_pow2(frame_length)
    num_frames = 1 + max(0, clip - frame_length) // frame_step
    return FrameParams(sr, frame_length, frame_step, fft_length, num_frames, clip)


def feature_dims(cfg: Any) -> tuple[int, int]:
    """Return ``(num_frames, num_features)`` for the configured backend."""
    fp = frame_params(cfg)
    if cfg.features.backend == "mfcc":
        return fp.num_frames, int(cfg.features.num_mfcc)
    return fp.num_frames, int(cfg.features.num_mel_bins)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _periodic_hann(n: int) -> np.ndarray:
    """TF-style periodic Hann window (matches ``tf.signal.hann_window``)."""
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(np.float32)


def _mel_filterbank(cfg: Any, fp: FrameParams) -> np.ndarray:
    """HTK-scale, un-normalised mel filterbank → shape ``(num_mel, 1+fft/2)``.

    These settings (``htk=True, norm=None``) make librosa match
    ``tf.signal.linear_to_mel_weight_matrix``.
    """
    return librosa.filters.mel(
        sr=fp.sample_rate,
        n_fft=fp.fft_length,
        n_mels=int(cfg.features.num_mel_bins),
        fmin=float(cfg.features.fmin),
        fmax=float(cfg.features.fmax),
        htk=True,
        norm=None,
    ).astype(np.float32)


def _normalize_waveform(audio: np.ndarray, mode: str, peak: float, floor: float) -> np.ndarray:
    """Peak-normalise so training and live-mic levels match (level invariance).

    Windows quieter than ``floor`` are left as-is so a silent mic / noise floor is
    not blown up to full scale.
    """
    if mode == "peak":
        m = float(np.max(np.abs(audio))) if audio.size else 0.0
        if m > floor:
            return (audio * (peak / m)).astype(np.float32)
    return np.asarray(audio, dtype=np.float32)


def _log_mel_np(audio: np.ndarray, cfg: Any, fp: FrameParams, mel_fb: np.ndarray) -> np.ndarray:
    window = _periodic_hann(fp.frame_length)
    idx = (
        np.arange(fp.frame_length)[None, :]
        + fp.frame_step * np.arange(fp.num_frames)[:, None]
    )
    frames = audio[idx] * window[None, :]                       # (T, frame_length)
    spectrum = np.fft.rfft(frames, n=fp.fft_length, axis=1)     # (T, 1+fft/2)
    power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)
    mel = power @ mel_fb.T                                      # (T, num_mel)
    return np.log(mel + float(cfg.features.log_offset)).astype(np.float32)


def _dct_mfcc(log_mel: np.ndarray, num_mfcc: int) -> np.ndarray:
    from scipy.fftpack import dct

    coeffs = dct(log_mel, type=2, axis=1, norm="ortho")
    return coeffs[:, :num_mfcc].astype(np.float32)


def _fix_frames(feat: np.ndarray, num_frames: int) -> np.ndarray:
    """Pad/crop the time axis so every backend yields exactly ``num_frames``."""
    t = feat.shape[0]
    if t == num_frames:
        return feat
    if t > num_frames:
        return feat[:num_frames]
    pad = np.zeros((num_frames - t, feat.shape[1]), dtype=feat.dtype)
    return np.concatenate([feat, pad], axis=0)


def _micro_frontend_np(audio: np.ndarray, cfg: Any, fp: FrameParams) -> np.ndarray:
    """TFLM micro-frontend features (best on-device parity). Requires the op."""
    try:
        import tensorflow as tf
        from tensorflow.lite.experimental.microfrontend.python.ops import (
            audio_microfrontend_op as micro,
        )
    except Exception as exc:  # pragma: no cover - optional path
        raise RuntimeError(
            "features.backend='micro_frontend' needs the TFLM audio_microfrontend "
            f"op, which is unavailable here ({exc}). Use backend='librosa' instead."
        )
    m = cfg.features.micro
    pcm16 = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)
    out = micro.audio_microfrontend(
        tf.constant(pcm16),
        sample_rate=fp.sample_rate,
        window_size=int(cfg.features.window_size_ms),
        window_step=int(cfg.features.window_step_ms),
        num_channels=int(cfg.features.num_mel_bins),
        upper_band_limit=float(m.upper_band_limit),
        lower_band_limit=float(m.lower_band_limit),
        enable_pcan=bool(m.enable_pcan),
        pcan_strength=float(m.pcan_strength),
        pcan_offset=float(m.pcan_offset),
        gain_bits=int(m.gain_bits),
        enable_log=bool(m.enable_log),
        scale_shift=int(m.scale_shift),
        out_scale=1,
        out_type=tf.float32,
    )
    return np.asarray(out.numpy(), dtype=np.float32)


# --------------------------------------------------------------------------- #
# NumPy reference extractor
# --------------------------------------------------------------------------- #
class FeatureExtractor:
    """Callable that maps a mono 16 kHz waveform to a ``(T, M, 1)`` feature map."""

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.backend = cfg.features.backend
        self.fp = frame_params(cfg)
        self.num_frames, self.num_features = feature_dims(cfg)
        self.output_shape = (self.num_frames, self.num_features, 1)
        self._mel_fb: np.ndarray | None = None
        if self.backend in ("librosa", "mfcc"):
            if not _HAVE_LIBROSA:  # pragma: no cover
                raise RuntimeError("librosa is required for the configured backend")
            self._mel_fb = _mel_filterbank(cfg, self.fp)
        self.norm_mode = str(cfg.features.get("normalize", "peak"))
        self.norm_peak = float(cfg.features.get("norm_peak", 0.95))
        self.norm_floor = float(cfg.features.get("norm_floor", 0.02))

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        audio = np.asarray(waveform, dtype=np.float32)
        audio = fix_length(audio, self.fp.clip_samples, mode="center")
        audio = _normalize_waveform(audio, self.norm_mode, self.norm_peak, self.norm_floor)
        if self.backend == "micro_frontend":
            feat = _micro_frontend_np(audio, self.cfg, self.fp)
        else:
            log_mel = _log_mel_np(audio, self.cfg, self.fp, self._mel_fb)
            feat = (
                _dct_mfcc(log_mel, self.num_features)
                if self.backend == "mfcc"
                else log_mel
            )
        feat = _fix_frames(feat, self.num_frames)
        return feat[..., np.newaxis].astype(np.float32)


# --------------------------------------------------------------------------- #
# TensorFlow graph extractor (for the training tf.data pipeline)
# --------------------------------------------------------------------------- #
def tf_feature_extractor(cfg: Any) -> tuple[Callable, tuple[int, int, int]]:
    """Return ``(fn, output_shape)`` where ``fn(waveform_tensor) -> [T, M, 1]``.

    Supports the ``librosa`` (log-mel) and ``mfcc`` backends in-graph. For
    ``micro_frontend`` the NumPy extractor must be used (via tf.numpy_function in
    the data pipeline); this raises to make that explicit.
    """
    import tensorflow as tf

    fp = frame_params(cfg)
    backend = cfg.features.backend
    if backend == "micro_frontend":
        raise NotImplementedError(
            "Use FeatureExtractor (NumPy) for micro_frontend; it has no tf.signal graph form."
        )

    mel_w = tf.constant(_mel_filterbank(cfg, fp).T, dtype=tf.float32)  # (1+fft/2, M)
    log_offset = float(cfg.features.log_offset)
    num_mfcc = int(cfg.features.num_mfcc)
    num_frames = fp.num_frames
    norm_mode = str(cfg.features.get("normalize", "peak"))
    norm_peak = float(cfg.features.get("norm_peak", 0.95))
    norm_floor = float(cfg.features.get("norm_floor", 0.02))

    def fn(waveform: "tf.Tensor") -> "tf.Tensor":
        wav = tf.cast(tf.reshape(waveform, [-1]), tf.float32)
        wav = wav[: fp.clip_samples]
        wav = tf.pad(wav, [[0, tf.maximum(0, fp.clip_samples - tf.shape(wav)[0])]])
        if norm_mode == "peak":
            peak = tf.reduce_max(tf.abs(wav))
            wav = tf.cond(peak > norm_floor, lambda: wav * (norm_peak / peak), lambda: wav)
        stft = tf.signal.stft(
            wav,
            frame_length=fp.frame_length,
            frame_step=fp.frame_step,
            fft_length=fp.fft_length,
            window_fn=tf.signal.hann_window,
            pad_end=False,
        )
        power = tf.abs(stft) ** 2
        mel = tf.matmul(power, mel_w)
        log_mel = tf.math.log(mel + log_offset)
        if backend == "mfcc":
            feat = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :num_mfcc]
        else:
            feat = log_mel
        feat = feat[:num_frames]
        feat = tf.ensure_shape(feat, [num_frames, feature_dims(cfg)[1]])
        return tf.expand_dims(feat, axis=-1)

    return fn, (num_frames, feature_dims(cfg)[1], 1)


# --------------------------------------------------------------------------- #
# Spec metadata
# --------------------------------------------------------------------------- #
def feature_spec(cfg: Any) -> dict[str, Any]:
    """Serialisable description of the feature space (saved next to the cache)."""
    fp = frame_params(cfg)
    t, m = feature_dims(cfg)
    return {
        "backend": cfg.features.backend,
        "sample_rate": fp.sample_rate,
        "clip_duration_ms": int(cfg.audio.clip_duration_ms),
        "window_size_ms": int(cfg.features.window_size_ms),
        "window_step_ms": int(cfg.features.window_step_ms),
        "frame_length": fp.frame_length,
        "frame_step": fp.frame_step,
        "fft_length": fp.fft_length,
        "num_mel_bins": int(cfg.features.num_mel_bins),
        "num_mfcc": int(cfg.features.num_mfcc),
        "num_frames": t,
        "num_features": m,
        "output_shape": [t, m, 1],
        "normalize": str(cfg.features.get("normalize", "peak")),
        "norm_peak": float(cfg.features.get("norm_peak", 0.95)),
        "norm_floor": float(cfg.features.get("norm_floor", 0.02)),
    }
