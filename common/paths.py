"""Small filesystem helpers used across the pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

__all__ = ["AUDIO_EXTS", "ensure_dir", "iter_audio_files"]

# Extensions we treat as importable audio. WAV/FLAC/OGG decode with libsndfile;
# MP3/M4A additionally need ffmpeg (installed via environment.yml).
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed and return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def iter_audio_files(root: str | Path) -> Iterator[Path]:
    """Yield audio files under ``root`` recursively, in stable sorted order."""
    root_path = Path(root)
    if not root_path.exists():
        return
    for path in sorted(root_path.rglob("*")):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTS:
            yield path
