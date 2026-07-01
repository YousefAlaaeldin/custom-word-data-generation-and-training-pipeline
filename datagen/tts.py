"""Pluggable text-to-speech backends.

Priority: **Piper** (neural, primary) -> **pyttsx3** (offline Windows SAPI5
fallback) -> **Silence** (a noise placeholder used only so smoke tests / wiring
can run when no real engine is installed). :func:`build_tts` degrades gracefully
so generation never hard-fails.

Each engine writes a WAV at its own native sample rate; the generation
orchestrator reloads, resamples to 16 kHz, varies, trims, and re-saves it.
"""

from __future__ import annotations

import glob
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import numpy as np

from common.logging_utils import get_logger
from preprocessing.audio_io import save_wav_pcm16

log = get_logger("tts")

__all__ = ["TTSEngine", "PiperTTS", "Pyttsx3TTS", "SilenceTTS", "build_tts", "TTSUnavailable"]


class TTSUnavailable(RuntimeError):
    """Raised when an engine cannot be constructed (missing binary/voices/lib)."""


class TTSEngine(ABC):
    """Common interface: synthesise ``text`` to ``out_path`` (returns success)."""

    name: str = "base"

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    @abstractmethod
    def synthesize(self, text: str, out_path: str | Path) -> bool:
        ...


def _wrote_audio(out_path: str | Path) -> bool:
    p = Path(out_path)
    # A valid WAV is larger than the 44-byte header.
    return p.is_file() and p.stat().st_size > 44


class PiperTTS(TTSEngine):
    """Neural TTS via the standalone Piper binary (text on stdin, WAV out)."""

    name = "piper"

    def __init__(self, cfg: Any, rng: np.random.Generator) -> None:
        super().__init__(rng)
        root = Path(cfg.paths._root)

        binary = str(cfg.tts.piper.binary)
        bpath = Path(binary)
        if not bpath.is_absolute():
            bpath = root / bpath
        if bpath.is_file():
            self.binary = str(bpath)
        elif shutil.which(binary):
            self.binary = binary
        else:
            raise TTSUnavailable(f"Piper binary not found: {binary}")

        voices_dir = Path(cfg.tts.piper.voices_dir)
        if not voices_dir.is_absolute():
            voices_dir = root / voices_dir
        explicit = list(cfg.tts.piper.voices)
        resolved: list[str] = []
        if explicit:
            for v in explicit:
                vp = Path(v)
                vp = vp if vp.is_absolute() else voices_dir / v
                if vp.is_file():
                    resolved.append(str(vp))
        else:
            resolved = sorted(glob.glob(str(voices_dir / "*.onnx")))
        if not resolved:
            raise TTSUnavailable(f"No Piper voices (*.onnx) under {voices_dir}")

        self.voices = resolved
        self.length_scale = tuple(cfg.tts.piper.length_scale)
        self.noise_scale = tuple(cfg.tts.piper.noise_scale)
        self.noise_w = tuple(cfg.tts.piper.noise_w)
        log.info("Piper ready: %d voice(s), binary=%s", len(self.voices), self.binary)

    def synthesize(self, text: str, out_path: str | Path) -> bool:
        voice = self.voices[int(self.rng.integers(0, len(self.voices)))]
        ls = self.rng.uniform(*self.length_scale)
        ns = self.rng.uniform(*self.noise_scale)
        nw = self.rng.uniform(*self.noise_w)
        cmd = [
            self.binary, "-m", voice, "-f", str(out_path),
            "--length_scale", f"{ls:.3f}",
            "--noise_scale", f"{ns:.3f}",
            "--noise_w", f"{nw:.3f}",
        ]
        try:
            proc = subprocess.run(
                cmd, input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60,
            )
        except Exception as exc:  # pragma: no cover - external process
            log.warning("Piper invocation failed: %s", exc)
            return False
        if proc.returncode != 0:
            log.warning(
                "Piper rc=%s: %s", proc.returncode,
                proc.stderr.decode("utf-8", "ignore")[:200],
            )
            return False
        return _wrote_audio(out_path)


class Pyttsx3TTS(TTSEngine):
    """Offline SAPI5 TTS via pyttsx3 (Windows system voices)."""

    name = "pyttsx3"

    def __init__(self, cfg: Any, rng: np.random.Generator) -> None:
        super().__init__(rng)
        try:
            import pyttsx3
        except Exception as exc:
            raise TTSUnavailable(f"pyttsx3 not importable: {exc}")
        self._pyttsx3 = pyttsx3
        try:
            engine = pyttsx3.init()
            self.voice_ids = [v.id for v in engine.getProperty("voices")] or [None]
            engine.stop()
        except Exception as exc:
            raise TTSUnavailable(f"pyttsx3 init failed: {exc}")
        self.rate = tuple(cfg.tts.pyttsx3.rate)
        self.volume = tuple(cfg.tts.pyttsx3.volume)
        log.info("pyttsx3 ready: %d system voice(s)", len(self.voice_ids))

    def synthesize(self, text: str, out_path: str | Path) -> bool:
        # A fresh engine per call sidesteps pyttsx3's well-known
        # repeated-save_to_file flush bug.
        try:
            engine = self._pyttsx3.init()
            vid = self.voice_ids[int(self.rng.integers(0, len(self.voice_ids)))]
            if vid:
                engine.setProperty("voice", vid)
            engine.setProperty("rate", int(self.rng.integers(self.rate[0], self.rate[1] + 1)))
            engine.setProperty("volume", float(self.rng.uniform(*self.volume)))
            engine.save_to_file(text, str(out_path))
            engine.runAndWait()
            engine.stop()
        except Exception as exc:  # pragma: no cover - external engine
            log.warning("pyttsx3 synthesis failed: %s", exc)
            return False
        return _wrote_audio(out_path)


class SilenceTTS(TTSEngine):
    """Placeholder that writes low-level noise so the pipeline can run headless.

    Clips are NOT speech — use only for smoke tests / wiring checks.
    """

    name = "silence"

    def __init__(self, cfg: Any, rng: np.random.Generator) -> None:
        super().__init__(rng)
        self.sr = int(cfg.audio.sample_rate)
        log.warning(
            "Using SilenceTTS placeholder: generated clips are NOISE, not speech. "
            "Install Piper (or pyttsx3) for a real dataset."
        )

    def synthesize(self, text: str, out_path: str | Path) -> bool:
        duration_s = float(self.rng.uniform(0.5, 1.0))
        n = int(duration_s * self.sr)
        audio = self.rng.standard_normal(n).astype(np.float32) * 0.05
        save_wav_pcm16(out_path, audio, self.sr)
        return True


def build_tts(
    cfg: Any,
    rng: Optional[np.random.Generator] = None,
    force: Optional[str] = None,
) -> TTSEngine:
    """Construct the best available TTS engine, honouring ``cfg.tts.engine``.

    ``force`` ("piper" | "pyttsx3" | "silence") overrides the configured engine,
    which is handy in tests. Always returns a usable engine.
    """
    rng = rng if rng is not None else np.random.default_rng(int(cfg.get("seed", 1337)))
    preference = force or cfg.tts.engine

    chains: dict[str, list[type[TTSEngine]]] = {
        "piper": [PiperTTS, Pyttsx3TTS, SilenceTTS],
        "pyttsx3": [Pyttsx3TTS, SilenceTTS],
        "silence": [SilenceTTS],
    }
    chain = chains.get(preference, [PiperTTS, Pyttsx3TTS, SilenceTTS])

    for engine_cls in chain:
        try:
            return engine_cls(cfg, rng)
        except TTSUnavailable as exc:
            log.warning("%s unavailable: %s", engine_cls.__name__, exc)
    return SilenceTTS(cfg, rng)
