"""Tests for configuration loading, validation, and path resolution."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from common import load_config
from common.config import DEFAULT_CONFIG_PATH, AttrDict, _validate


def test_default_config_loads():
    cfg = load_config()
    assert cfg.wakeword == "hey zen"
    assert cfg.audio.sample_rate == 16000
    assert cfg.features.backend in {"librosa", "micro_frontend", "mfcc"}
    assert cfg.model.architecture == "ds_cnn"


def test_paths_are_absolute_and_rooted():
    cfg = load_config()
    root = Path(cfg.paths._root)
    assert root.is_absolute()
    for key in ("dataset_dir", "positive_dir", "output_dir", "manifest"):
        p = Path(cfg.paths[key])
        assert p.is_absolute(), f"{key} should be absolute"
        # every data path lives under the project root
        assert str(p).startswith(str(root))


def test_attrdict_dotted_and_item_access_match():
    cfg = load_config()
    assert cfg.audio.sample_rate == cfg["audio"]["sample_rate"]
    assert cfg.dataset.splits.train == cfg["dataset"]["splits"]["train"]


def test_splits_sum_to_one():
    cfg = load_config()
    s = cfg.dataset.splits
    assert abs(s.train + s.val + s.test - 1.0) < 1e-6


def test_smoke_overrides_applied():
    base = load_config(smoke=False)
    smoke = load_config(smoke=True)
    assert smoke._smoke is True
    assert smoke.training.epochs == base.smoke.epochs
    assert smoke.dataset.positive_target == base.smoke.positive_target
    assert smoke.export.representative_samples == base.smoke.representative_samples


def test_invalid_backend_rejected():
    cfg = load_config()
    cfg.features.backend = "not_a_backend"
    with pytest.raises(ValueError):
        _validate(cfg)


def test_invalid_splits_rejected():
    cfg = load_config()
    cfg.dataset.splits.train = 0.9  # now sums to 1.1
    with pytest.raises(ValueError):
        _validate(cfg)


def test_default_config_path_exists():
    assert DEFAULT_CONFIG_PATH.is_file()
