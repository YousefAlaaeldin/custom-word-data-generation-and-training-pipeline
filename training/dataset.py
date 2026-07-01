"""``tf.data`` input pipeline.

Each split is built straight from the manifest's WAV clips:

    file -> decode (16 kHz mono) -> fix length -> [augment] -> features -> (X, y)

Training uses on-the-fly **waveform** augmentation (so noise/shift/gain/reverb
are applied before the frontend); validation/test skip augmentation and cache
their features in memory for speed.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import tensorflow as tf

from common import get_logger, resolve_clip_path, target_for_label
from preprocessing.features import FeatureExtractor, frame_params, tf_feature_extractor
from augmentation.augment import tf_augment_fn

log = get_logger("dataset")
AUTOTUNE = tf.data.AUTOTUNE

__all__ = ["make_dataset", "split_labels", "compute_class_weight"]


def _tf_fix_length(wav: "tf.Tensor", n: int) -> "tf.Tensor":
    """Center-crop or symmetrically zero-pad ``wav`` to exactly ``n`` samples."""
    length = tf.shape(wav)[0]

    def crop():
        start = (length - n) // 2
        return wav[start : start + n]

    def pad():
        total = n - length
        left = total // 2
        return tf.pad(wav, [[left, total - left]])

    out = tf.cond(length >= n, crop, pad)
    return tf.ensure_shape(out, [n])


def _decode_wav(path: "tf.Tensor", clip_n: int) -> "tf.Tensor":
    raw = tf.io.read_file(path)
    wav, _ = tf.audio.decode_wav(raw, desired_channels=1)
    return _tf_fix_length(tf.squeeze(wav, axis=-1), clip_n)


def _feature_map_fn(cfg: Any) -> tuple[Callable, tuple[int, int, int]]:
    """Return ``(fn, output_shape)`` mapping a waveform tensor to features.

    Uses the fast ``tf.signal`` graph for log-mel/MFCC; falls back to the NumPy
    extractor (via ``tf.numpy_function``) for the micro_frontend backend.
    """
    if cfg.features.backend == "micro_frontend":
        extractor = FeatureExtractor(cfg)
        shape = extractor.output_shape

        def fn(waveform):
            out = tf.numpy_function(
                lambda x: extractor(np.asarray(x, np.float32)).astype(np.float32),
                [waveform], tf.float32,
            )
            out.set_shape(shape)
            return out

        return fn, shape

    return tf_feature_extractor(cfg)


def split_labels(rows: list[dict[str, str]]) -> np.ndarray:
    return np.array([target_for_label(r["label"]) for r in rows], dtype=np.int64)


def compute_class_weight(labels: np.ndarray) -> dict[int, float] | None:
    """Balanced class weights ``n / (2 * count_c)``; None if a class is absent."""
    labels = np.asarray(labels).astype(int)
    n = labels.shape[0]
    n_pos = int(labels.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    return {0: n / (2.0 * n_neg), 1: n / (2.0 * n_pos)}


def make_dataset(
    cfg: Any,
    rows: list[dict[str, str]],
    augment: bool,
    shuffle: bool,
    batch_size: int,
    sample_weights: list[float] | None = None,
) -> tuple["tf.data.Dataset", tuple[int, int, int]]:
    """Build a batched dataset for the given manifest rows.

    Yields ``(features, label)`` by default. When ``sample_weights`` is given
    (one float per row, same order) it instead yields ``(features, label,
    weight)`` so Keras applies per-sample loss weighting — this is how the
    on-device ``recording`` clips are upweighted. Weights ride along through
    shuffle/augment so they stay aligned with their clip.
    """
    paths = [str(resolve_clip_path(cfg, r["path"])) for r in rows]
    labels = [float(target_for_label(r["label"])) for r in rows]
    clip_n = frame_params(cfg).clip_samples
    feature_fn, out_shape = _feature_map_fn(cfg)
    augment_fn = tf_augment_fn(cfg) if augment else None
    use_w = sample_weights is not None

    slices = [tf.constant(paths), tf.constant(labels, dtype=tf.float32)]
    if use_w:
        slices.append(tf.constant(sample_weights, dtype=tf.float32))
    ds = tf.data.Dataset.from_tensor_slices(tuple(slices))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=int(cfg.get("seed", 1337)),
                        reshuffle_each_iteration=True)

    if use_w:
        def load(path, label, weight):
            return _decode_wav(path, clip_n), tf.reshape(label, [1]), weight
        ds = ds.map(load, num_parallel_calls=AUTOTUNE)
        if augment_fn is not None:
            ds = ds.map(lambda w, y, sw: (augment_fn(w), y, sw), num_parallel_calls=AUTOTUNE)
        ds = ds.map(lambda w, y, sw: (feature_fn(w), y, sw), num_parallel_calls=AUTOTUNE)
    else:
        def load(path, label):
            return _decode_wav(path, clip_n), tf.reshape(label, [1])
        ds = ds.map(load, num_parallel_calls=AUTOTUNE)
        if augment_fn is not None:
            ds = ds.map(lambda w, y: (augment_fn(w), y), num_parallel_calls=AUTOTUNE)
        ds = ds.map(lambda w, y: (feature_fn(w), y), num_parallel_calls=AUTOTUNE)

    if not augment:
        ds = ds.cache()  # deterministic features -> cache in memory
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds, out_shape
