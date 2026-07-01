"""Shared utilities: configuration, logging, and filesystem helpers."""

from __future__ import annotations

from .config import AttrDict, DEFAULT_CONFIG_PATH, load_config
from .logging_utils import get_logger, setup_logging
from .manifest import read_manifest, resolve_clip_path, rows_for_split, target_for_label
from .paths import AUDIO_EXTS, ensure_dir, iter_audio_files

__all__ = [
    "AttrDict",
    "DEFAULT_CONFIG_PATH",
    "load_config",
    "get_logger",
    "setup_logging",
    "read_manifest",
    "resolve_clip_path",
    "rows_for_split",
    "target_for_label",
    "AUDIO_EXTS",
    "ensure_dir",
    "iter_audio_files",
]
