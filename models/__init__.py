"""Model registry: build DS-CNN / Tiny-CNN / MobileNet-tiny from config.

TensorFlow is imported lazily (only when a model is actually built) so that
``import models`` stays cheap for tooling that just needs ``input_shape_from_cfg``
or the architecture list.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from preprocessing.features import feature_dims

__all__ = [
    "ARCHITECTURES",
    "build_model",
    "input_shape_from_cfg",
    "estimate_int8_size_kb",
    "model_stats",
]

ARCHITECTURES = ("ds_cnn", "tiny_cnn", "mobilenet_tiny")


def _builders() -> dict[str, Callable]:
    from models.ds_cnn import build_ds_cnn
    from models.mobilenet_tiny import build_mobilenet_tiny
    from models.tiny_cnn import build_tiny_cnn

    return {
        "ds_cnn": build_ds_cnn,
        "tiny_cnn": build_tiny_cnn,
        "mobilenet_tiny": build_mobilenet_tiny,
    }


def input_shape_from_cfg(cfg: Any) -> tuple[int, int, int]:
    """Model input shape ``(T, M, 1)`` derived from the feature configuration."""
    t, m = feature_dims(cfg)
    return (t, m, 1)


def build_model(cfg: Any, input_shape: Optional[tuple[int, int, int]] = None):
    """Construct the Keras model named by ``cfg.model.architecture``."""
    arch = cfg.model.architecture
    builders = _builders()
    if arch not in builders:
        raise ValueError(
            f"Unknown architecture '{arch}'. Choose one of {sorted(builders)}."
        )
    shape = input_shape or input_shape_from_cfg(cfg)
    return builders[arch](cfg, shape)


def estimate_int8_size_kb(model) -> float:
    """Rough INT8 size estimate (~1 byte/parameter). Real size is measured at export."""
    return model.count_params() / 1024.0


def model_stats(model) -> dict[str, Any]:
    return {
        "name": model.name,
        "params": int(model.count_params()),
        "est_int8_kb": round(estimate_int8_size_kb(model), 1),
        "input_shape": tuple(model.input_shape),
        "output_shape": tuple(model.output_shape),
    }
