"""Centralised logging setup shared by every CLI in the pipeline."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

__all__ = ["setup_logging", "get_logger"]

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"
_ROOT_NAME = "heyzen"
_configured = False


def setup_logging(
    level: str = "INFO", log_file: str | Path | None = None
) -> logging.Logger:
    """Configure the ``heyzen`` logger once and return it.

    Subsequent calls only adjust the level, so importing modules can call this
    freely without stacking duplicate handlers.
    """
    global _configured
    logger = logging.getLogger(_ROOT_NAME)
    resolved = getattr(logging, str(level).upper(), logging.INFO)
    logger.setLevel(resolved)

    if not _configured:
        logger.propagate = False
        formatter = logging.Formatter(_LOG_FORMAT, _DATE_FORMAT)

        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(formatter)
        logger.addHandler(stream)

        if log_file is not None:
            path = Path(log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        _configured = True

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the shared ``heyzen`` namespace."""
    return logging.getLogger(f"{_ROOT_NAME}.{name}")
