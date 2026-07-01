#!/usr/bin/env python
"""CLI: evaluate a trained model and write output/evaluation_report.md.

Examples
--------
    python evaluate.py                       # evaluate the test split
    python evaluate.py --split all           # all splits
    python evaluate.py --threshold 0.7       # force an operating threshold
    python evaluate.py --model output/checkpoints/best.keras
"""

from __future__ import annotations

import argparse

from common import load_config, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    parser.add_argument("--model", default=None, help="Path to a .keras model.")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Force a decision threshold instead of the recommendation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    setup_logging(cfg.logging.level)
    from evaluation.evaluate import evaluate

    evaluate(cfg, split=args.split, model_path=args.model, threshold=args.threshold)


if __name__ == "__main__":
    main()
