#!/usr/bin/env python
"""CLI: train the Hey-Zen wake-word model.

Examples
--------
    python train.py                       # full training from config
    python train.py --smoke               # 1-epoch tiny run (wiring check)
    python train.py --arch tiny_cnn       # override the architecture
    python train.py --resume              # continue from checkpoints/last.keras

Watch progress live:
    output/plots/training_curves.png            (updates every epoch)
    tensorboard --logdir "output/logs/tensorboard"
"""

from __future__ import annotations

import argparse

from common import load_config, setup_logging
from models import ARCHITECTURES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arch", choices=list(ARCHITECTURES), default=None,
                        help="Override model.architecture from the config.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from output/checkpoints/last.keras.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    if args.arch:
        cfg.model.architecture = args.arch
    setup_logging(cfg.logging.level)
    # Import after logging is configured (keeps TF import noise out of --help).
    from training.train import train

    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
