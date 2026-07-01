"""Audio-domain variation applied to synthesised TTS clips to widen diversity.

These transforms run *after* synthesis, on top of any engine-level variation
(e.g. Piper's length/noise scales), so even a single voice yields many distinct
renderings of "hey zen".
"""

from __future__ import annotations

from typing import Any

import numpy as np

from common.logging_utils import get_logger

try:
    import librosa

    _HAVE_LIBROSA = True
except Exception:  # pragma: no cover
    _HAVE_LIBROSA = False

log = get_logger("variation")

__all__ = ["sample_variation", "apply_variation"]


def sample_variation(variation_cfg: Any, rng: np.random.Generator) -> dict[str, float]:
    """Draw one set of variation parameters from the configured ranges."""
    return {
        "pitch": float(rng.uniform(*variation_cfg.pitch_semitones)),
        "speed": float(rng.uniform(*variation_cfg.speed)),
        "volume": float(rng.uniform(*variation_cfg.volume)),
    }


def apply_variation(
    audio: np.ndarray, sr: int, params: dict[str, float]
) -> np.ndarray:
    """Apply time-stretch, pitch-shift, and gain. Robust to short/odd inputs."""
    a = np.asarray(audio, dtype=np.float32)

    if _HAVE_LIBROSA and a.size > 0:
        speed = float(params.get("speed", 1.0))
        if abs(speed - 1.0) > 1e-3:
            try:
                a = librosa.effects.time_stretch(a, rate=speed)
            except Exception as exc:  # pragma: no cover - defensive
                log.debug("time_stretch skipped: %s", exc)

        pitch = float(params.get("pitch", 0.0))
        if abs(pitch) > 1e-3:
            try:
                a = librosa.effects.pitch_shift(a, sr=sr, n_steps=pitch)
            except Exception as exc:  # pragma: no cover - defensive
                log.debug("pitch_shift skipped: %s", exc)

    a = a * float(params.get("volume", 1.0))
    return np.clip(a, -1.0, 1.0).astype(np.float32)
