"""Inference helpers shared by the live mic test and other consumers."""

from __future__ import annotations

from .predictor import Predictor, default_model_path

__all__ = ["Predictor", "default_model_path"]
