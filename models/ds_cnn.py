"""DS-CNN — Depthwise Separable CNN keyword spotter (the default architecture).

Follows the "Hello Edge" KWS design: a strided convolutional stem followed by a
stack of depthwise-separable blocks, global average pooling, and a sigmoid head.
Small and quantisation-friendly for the ESP32-S3.
"""

from __future__ import annotations

from typing import Any

from tensorflow import keras

from models.common import classification_head, conv_bn_relu, separable_block

__all__ = ["build_ds_cnn"]


def build_ds_cnn(cfg: Any, input_shape: tuple[int, int, int]) -> keras.Model:
    p = cfg.model.ds_cnn
    inputs = keras.Input(shape=input_shape, name="features")
    # Strided stem downsamples time/frequency to keep the model tiny.
    x = conv_bn_relu(inputs, int(p.stem_filters), tuple(p.stem_kernel),
                     stride=2, name="stem")
    # The first `downsample_blocks` separable blocks use stride 2. Each one
    # quarters the feature map, so the 1x1 pointwise convs (the bulk of the MACs)
    # get 4x cheaper — this is what keeps the model real-time on the ESP32-S3.
    n_down = int(p.get("downsample_blocks", 0))
    for i in range(int(p.blocks)):
        stride = 2 if i < n_down else 1
        x = separable_block(x, int(p.filters), kernel=3, stride=stride, name=f"ds{i + 1}")
    outputs = classification_head(x, float(p.dropout))
    return keras.Model(inputs, outputs, name="ds_cnn")
