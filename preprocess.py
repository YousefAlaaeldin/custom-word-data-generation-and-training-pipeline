#!/usr/bin/env python
"""CLI: precompute and cache features from the dataset manifest.

Reads ``dataset/manifest.csv``, extracts features for every clip with the NumPy
reference :class:`FeatureExtractor`, and caches one ``.npz`` per split under
``output/features/`` (plus ``feature_spec.json``). The cache is the fast,
deterministic (no-augmentation) feature store used by evaluation and quick
training runs; the training pipeline can instead augment waveforms on the fly.

Examples
--------
    python preprocess.py
    python preprocess.py --smoke
    python preprocess.py --splits val test --limit 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from common import (
    ensure_dir,
    get_logger,
    load_config,
    read_manifest,
    resolve_clip_path,
    rows_for_split,
    setup_logging,
    target_for_label,
)
from preprocessing.audio_io import load_audio
from preprocessing.features import FeatureExtractor, feature_spec

log = get_logger("preprocess")
SPLITS = ("train", "val", "test")


def preprocess_split(cfg, extractor, rows, split, limit=None):
    rows = rows_for_split(rows, split)
    if limit:
        rows = rows[:limit]
    if not rows:
        log.warning("split '%s' has no rows; skipping", split)
        return None

    sr = int(cfg.audio.sample_rate)
    features = np.empty((len(rows), *extractor.output_shape), dtype=np.float32)
    targets = np.empty(len(rows), dtype=np.int8)
    labels, paths = [], []

    kept = 0
    for row in tqdm(rows, desc=split, unit="clip"):
        clip_path = resolve_clip_path(cfg, row["path"])
        try:
            audio, _ = load_audio(clip_path, target_sr=sr, mono=True)
        except Exception as exc:
            log.warning("skip unreadable clip %s: %s", clip_path, exc)
            continue
        features[kept] = extractor(audio)
        targets[kept] = target_for_label(row["label"])
        labels.append(row["label"])
        paths.append(row["path"])
        kept += 1

    features = features[:kept]
    targets = targets[:kept]
    out_dir = ensure_dir(Path(cfg.paths.output_dir) / "features")
    out_path = out_dir / f"{split}.npz"
    np.savez(
        out_path,
        X=features,
        y=targets,
        labels=np.array(labels),
        paths=np.array(paths),
    )
    pos = int(targets.sum())
    log.info("  %-5s -> %s  (%d clips: %d pos / %d neg, X=%s)",
             split, out_path.name, kept, pos, kept - pos, features.shape)
    return out_path


def run(cfg, splits, limit=None):
    rows = read_manifest(cfg)
    extractor = FeatureExtractor(cfg)
    out_dir = ensure_dir(Path(cfg.paths.output_dir) / "features")

    spec = feature_spec(cfg)
    with (out_dir / "feature_spec.json").open("w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)
    log.info("Feature backend=%s, shape=%s -> %s",
             spec["backend"], spec["output_shape"], out_dir)

    for split in splits:
        preprocess_split(cfg, extractor, rows, split, limit=limit)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N clips per split (quick checks).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    setup_logging(cfg.logging.level)
    run(cfg, args.splits, limit=args.limit)


if __name__ == "__main__":
    main()
