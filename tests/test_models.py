"""Tests for Step 5: model builders, registry, output shape, and size budget."""

from __future__ import annotations

import numpy as np
import pytest

from common import load_config
from models import (
    ARCHITECTURES,
    build_model,
    estimate_int8_size_kb,
    input_shape_from_cfg,
    model_stats,
)

# Hard ceiling from the spec; the INT8 model must come in well under this.
SIZE_CEILING_KB = 500.0
SIZE_TARGET_KB = 250.0


@pytest.fixture
def cfg():
    # Function-scoped: each test gets a fresh config so mutating
    # cfg.model.architecture in one test cannot leak into another.
    return load_config()


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_build_each_architecture(cfg, arch):
    cfg.model.architecture = arch
    model = build_model(cfg)
    assert model.name == arch
    # input (None, 74, 40, 1), output (None, 1)
    assert tuple(model.input_shape) == (None, 74, 40, 1)
    assert tuple(model.output_shape) == (None, 1)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_forward_pass_is_probability(cfg, arch):
    cfg.model.architecture = arch
    model = build_model(cfg)
    x = np.random.randn(4, *input_shape_from_cfg(cfg)).astype("float32")
    y = model.predict(x, verbose=0)
    assert y.shape == (4, 1)
    assert np.all((y >= 0.0) & (y <= 1.0))  # sigmoid output


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_size_budget(cfg, arch):
    cfg.model.architecture = arch
    model = build_model(cfg)
    kb = estimate_int8_size_kb(model)
    assert kb < SIZE_CEILING_KB, f"{arch} ~{kb:.1f} KB exceeds {SIZE_CEILING_KB} KB ceiling"


def test_default_is_ds_cnn(cfg):
    assert cfg.model.architecture == "ds_cnn"
    model = build_model(cfg)
    assert model.name == "ds_cnn"
    stats = model_stats(model)
    assert stats["params"] > 0
    assert stats["est_int8_kb"] < SIZE_TARGET_KB  # default comfortably under target


def test_unknown_architecture_raises(cfg):
    cfg.model.architecture = "does_not_exist"
    with pytest.raises(ValueError):
        build_model(cfg)


def test_output_layer_is_sigmoid(cfg):
    cfg.model.architecture = "ds_cnn"
    model = build_model(cfg)
    last = model.get_layer("output")
    # activation may be stored as a function or string depending on Keras version
    act = getattr(last.activation, "__name__", str(last.activation))
    assert "sigmoid" in act
