"""Tests for Step 6: tf.data pipeline + end-to-end training smoke (uses TF)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common import load_config, read_manifest, rows_for_split
from preprocessing.audio_io import save_wav_pcm16
from datagen.generate import Row, assign_splits, write_manifest
from training.dataset import compute_class_weight, make_dataset


def _write_clip(path: Path, kind: str, sr: int = 16000, dur: float = 1.2) -> None:
    n = int(dur * sr)
    if kind == "pos":
        audio = 0.4 * np.sin(2 * np.pi * 300 * np.arange(n) / sr)
    else:
        rng = np.random.default_rng(abs(hash(str(path))) % (2**32))
        audio = 0.1 * rng.standard_normal(n)
    save_wav_pcm16(path, audio.astype(np.float32), sr)


def _tiny_dataset(tmp_path: Path, per_class: int = 8):
    """Write a tiny on-disk dataset + manifest and return the configured cfg."""
    cfg = load_config(smoke=True)  # epochs=1, batch=8
    cfg.paths._root = str(tmp_path)
    cfg.paths.positive_dir = str(tmp_path / "dataset" / "positive")
    cfg.paths.negative_dir = str(tmp_path / "dataset" / "negative")
    cfg.paths.noise_dir = str(tmp_path / "dataset" / "noise")
    cfg.paths.output_dir = str(tmp_path / "output")
    cfg.paths.manifest = str(tmp_path / "dataset" / "manifest.csv")
    cfg.model.architecture = "tiny_cnn"
    # Splits that guarantee both classes appear in train/val/test for this size.
    cfg.dataset.splits.train = 0.5
    cfg.dataset.splits.val = 0.25
    cfg.dataset.splits.test = 0.25

    pos_dir = Path(cfg.paths.positive_dir)
    neg_dir = Path(cfg.paths.negative_dir)
    pos_dir.mkdir(parents=True, exist_ok=True)
    neg_dir.mkdir(parents=True, exist_ok=True)

    rows: list[Row] = []
    for i in range(per_class):
        p = pos_dir / f"pos_{i}.wav"
        _write_clip(p, "pos")
        rows.append(Row(p.relative_to(tmp_path).as_posix(), "positive", "synth"))
        n = neg_dir / f"neg_{i}.wav"
        _write_clip(n, "neg")
        rows.append(Row(n.relative_to(tmp_path).as_posix(), "negative", "synth"))

    assign_splits(rows, cfg.dataset.splits, np.random.default_rng(0))
    write_manifest(cfg, rows)
    return cfg


def test_compute_class_weight():
    assert compute_class_weight(np.array([0, 0, 1, 1])) == {0: 1.0, 1: 1.0}
    # imbalanced: rarer class gets the larger weight
    cw = compute_class_weight(np.array([0, 0, 0, 1]))
    assert cw[1] > cw[0]
    assert compute_class_weight(np.array([0, 0, 0])) is None  # single class


def test_make_dataset_yields_correct_shapes(tmp_path: Path):
    cfg = _tiny_dataset(tmp_path)
    train_rows = rows_for_split(read_manifest(cfg), "train")
    ds, shape = make_dataset(cfg, train_rows, augment=False, shuffle=False, batch_size=4)
    assert shape == (74, 40, 1)
    x_batch, y_batch = next(iter(ds))
    assert x_batch.shape[1:] == (74, 40, 1)
    assert y_batch.shape[-1] == 1


def test_make_dataset_threads_sample_weights(tmp_path: Path):
    """With sample_weights given, the dataset yields aligned (X, y, weight)."""
    cfg = _tiny_dataset(tmp_path)
    train_rows = rows_for_split(read_manifest(cfg), "train")
    weights = [float(i + 1) for i in range(len(train_rows))]
    ds, _ = make_dataset(cfg, train_rows, augment=False, shuffle=False,
                         batch_size=4, sample_weights=weights)
    batch = next(iter(ds))
    assert len(batch) == 3                       # (features, label, weight)
    x_batch, y_batch, w_batch = batch
    assert x_batch.shape[1:] == (74, 40, 1)
    assert y_batch.shape[-1] == 1
    # unshuffled => weights arrive in row order, aligned with their clip
    np.testing.assert_allclose(w_batch.numpy(), weights[:4])


@pytest.mark.slow
def test_end_to_end_smoke_fit(tmp_path: Path):
    from training.train import train

    cfg = _tiny_dataset(tmp_path)
    metrics = train(cfg)

    out = Path(cfg.paths.output_dir)
    assert (out / "model.keras").is_file()
    assert (out / "training_metrics.json").is_file()
    assert (out / "feature_spec.json").is_file()
    assert (out / "plots" / "training_curves.png").is_file()
    assert (out / "checkpoints" / "last.keras").is_file()
    assert metrics["epochs_run"] == 1
    assert "val" in metrics["final"] and "test" in metrics["final"]
