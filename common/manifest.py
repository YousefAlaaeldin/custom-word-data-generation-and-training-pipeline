"""Reading the dataset manifest produced by ``generate_dataset.py``."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

__all__ = ["read_manifest", "target_for_label", "rows_for_split", "resolve_clip_path"]


def read_manifest(cfg: Any) -> list[dict[str, str]]:
    """Load ``cfg.paths.manifest`` into a list of dict rows."""
    path = Path(cfg.paths.manifest)
    if not path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {path}. Run generate_dataset.py first."
        )
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def target_for_label(label: str) -> int:
    """Binary training target: 1 for the wake word, 0 for everything else."""
    return 1 if label == "positive" else 0


def rows_for_split(rows: list[dict[str, str]], split: str) -> list[dict[str, str]]:
    return [r for r in rows if r.get("split") == split]


def resolve_clip_path(cfg: Any, rel_or_abs: str) -> Path:
    """Resolve a manifest path (stored relative to the project root) to absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else Path(cfg.paths._root) / p
