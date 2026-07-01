"""Tiny-CNN — the smallest option: a couple of conv+pool blocks then a head.

Useful as a fast baseline and a lower bound on size/latency.
"""

from __future__ import annotations

from typing import Any

from tensorflow import keras

from models.common import classification_head, conv_bn_relu

L = keras.layers

__all__ = ["build_tiny_cnn"]


def build_tiny_cnn(cfg: Any, input_shape: tuple[int, int, int]) -> keras.Model:
    p = cfg.model.tiny_cnn
    inputs = keras.Input(shape=input_shape, name="features")
    x = inputs
    for i, filters in enumerate(p.filters):
        x = conv_bn_relu(x, int(filters), kernel=3, stride=1, name=f"c{i + 1}")
        x = L.MaxPooling2D(pool_size=2, name=f"pool{i + 1}")(x)
    outputs = classification_head(x, float(p.dropout))
    return keras.Model(inputs, outputs, name="tiny_cnn")
