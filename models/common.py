"""Shared Keras building blocks for the wake-word models.

All three architectures share the same input (a ``(T, M, 1)`` feature map) and
the same single-sigmoid head, so they are interchangeable behind the registry.
"""

from __future__ import annotations

from tensorflow import keras

L = keras.layers

__all__ = ["conv_bn_relu", "separable_block", "classification_head"]


def conv_bn_relu(x, filters: int, kernel, stride=1, name: str = ""):
    """Standard Conv2D -> BatchNorm -> ReLU."""
    x = L.Conv2D(filters, kernel, strides=stride, padding="same",
                 use_bias=False, name=f"{name}_conv")(x)
    x = L.BatchNormalization(name=f"{name}_bn")(x)
    return L.ReLU(name=f"{name}_relu")(x)


def separable_block(x, filters: int, kernel=3, stride=1, name: str = ""):
    """Depthwise 3x3 -> BN -> ReLU -> pointwise 1x1 -> BN -> ReLU (MobileNet-style)."""
    x = L.DepthwiseConv2D(kernel, strides=stride, padding="same",
                          use_bias=False, name=f"{name}_dw")(x)
    x = L.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = L.ReLU(name=f"{name}_dw_relu")(x)
    x = L.Conv2D(filters, 1, padding="same", use_bias=False, name=f"{name}_pw")(x)
    x = L.BatchNormalization(name=f"{name}_pw_bn")(x)
    return L.ReLU(name=f"{name}_pw_relu")(x)


def classification_head(x, dropout: float, name: str = "head"):
    """Global average pool -> optional dropout -> single sigmoid (wake probability)."""
    x = L.GlobalAveragePooling2D(name=f"{name}_gap")(x)
    if dropout and dropout > 0:
        x = L.Dropout(dropout, name=f"{name}_drop")(x)
    return L.Dense(1, activation="sigmoid", name="output")(x)
