#!/usr/bin/env python
"""CLI: export the trained model to float32 + INT8 TFLite.

Examples
--------
    python export_tflite.py                 # float32 + INT8 + labels + report
    python export_tflite.py --no-float       # INT8 only
    python export_tflite.py --c-array        # also emit a C header for embedding
    python export_tflite.py --model output/checkpoints/best.keras
"""

from __future__ import annotations

import argparse

from common import load_config, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model", default=None, help="Path to a .keras model.")
    parser.add_argument("--no-float", action="store_true", help="Skip the float32 export.")
    parser.add_argument("--no-int8", action="store_true", help="Skip the INT8 export.")
    parser.add_argument("--c-array", action="store_true", help="Also emit a C array header.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    setup_logging(cfg.logging.level)
    from export.export_tflite import export

    export(cfg, model_path=args.model, do_float=not args.no_float,
           do_int8=not args.no_int8, c_array=True if args.c_array else None)


if __name__ == "__main__":
    main()
