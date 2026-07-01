#!/usr/bin/env python
"""CLI: generate the Hey-Zen dataset (positives, hard negatives, negatives, manifest).

Examples
--------
    python generate_dataset.py                         # full run, config defaults
    python generate_dataset.py --smoke                 # tiny fast run
    python generate_dataset.py --only negatives        # re-import negatives only
    python generate_dataset.py --tts pyttsx3           # force a TTS engine
    python generate_dataset.py --rebuild-manifest      # just re-scan clips on disk
                                                       # (folds in recorded/ — no TTS)
"""

from __future__ import annotations

import argparse

from common import load_config, setup_logging
from datagen.generate import generate_dataset, rebuild_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None,
                        help="Path to YAML config (default: config/hey_zen.yaml).")
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny fast run using the config's smoke: overrides.")
    parser.add_argument("--only", nargs="+",
                        choices=["positives", "hard_negatives", "negatives"],
                        help="Regenerate only these group(s); others are preserved.")
    parser.add_argument("--tts", choices=["piper", "pyttsx3", "silence"], default=None,
                        help="Force a TTS engine instead of config tts.engine.")
    parser.add_argument("--rebuild-manifest", action="store_true",
                        help="Rebuild manifest.csv from clips already on disk (incl. "
                             "recorded/) without synthesising — folds in recordings fast.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    setup_logging(cfg.logging.level)
    if args.rebuild_manifest:
        rebuild_manifest(cfg)
        return
    generate_dataset(cfg, only=args.only, force_tts=args.tts)


if __name__ == "__main__":
    main()
