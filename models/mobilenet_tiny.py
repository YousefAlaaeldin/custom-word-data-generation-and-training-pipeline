"""MobileNet-tiny — a MobileNetV1-style stack scaled down by a width multiplier.

Provided for comparison with DS-CNN. ``alpha`` (model.mobilenet_tiny.alpha)
scales every layer's width; the default 0.25 keeps it comfortably tiny.
"""

from __future__ import annotations

from typing import Any

from tensorflow import keras

from models.common import classification_head, conv_bn_relu, separable_block

__all__ = ["build_mobilenet_tiny"]

# (filters, stride) per block, before width scaling.
_BLOCKS = [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1)]


def build_mobilenet_tiny(cfg: Any, input_shape: tuple[int, int, int]) -> keras.Model:
    p = cfg.model.mobilenet_tiny
    alpha = float(p.alpha)

    def width(base: int) -> int:
        return max(8, int(base * alpha))

    inputs = keras.Input(shape=input_shape, name="features")
    x = conv_bn_relu(inputs, width(32), kernel=3, stride=2, name="stem")
    for i, (filters, stride) in enumerate(_BLOCKS):
        x = separable_block(x, width(filters), kernel=3, stride=stride, name=f"mb{i + 1}")
    outputs = classification_head(x, float(p.dropout))
    return keras.Model(inputs, outputs, name="mobilenet_tiny")
