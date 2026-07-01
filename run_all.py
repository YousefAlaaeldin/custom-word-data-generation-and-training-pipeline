#!/usr/bin/env python
"""CLI: run the whole pipeline end to end.

    generate_dataset -> [preprocess] -> train -> evaluate -> export

Examples
--------
    python run_all.py                       # full pipeline from config
    python run_all.py --smoke               # tiny fast wiring check
    python run_all.py --smoke --tts silence # smoke without Piper/SAPI installed
    python run_all.py --skip-generate       # reuse the existing manifest
    python run_all.py --arch tiny_cnn
"""

from __future__ import annotations

import argparse

from common import get_logger, load_config, setup_logging

log = get_logger("run_all")


def _banner(stage: str) -> None:
    log.info("=" * 60)
    log.info(">>> %s", stage)
    log.info("=" * 60)


def run_all(cfg, do_generate=True, do_preprocess=False, tts=None) -> dict:
    from datagen.generate import generate_dataset
    from evaluation.evaluate import evaluate
    from export.export_tflite import export
    from training.train import train

    if do_generate:
        _banner("1/5 generate_dataset")
        generate_dataset(cfg, force_tts=tts)
    else:
        log.info("skipping dataset generation (using existing manifest)")

    if do_preprocess:
        _banner("preprocess (feature cache)")
        from preprocess import run as preprocess_run

        preprocess_run(cfg, ("train", "val", "test"))

    _banner("2/5 train")
    train(cfg)

    _banner("3/5 evaluate")
    result = evaluate(cfg, split="test")

    _banner("4/5 export")
    export_summary = export(cfg)

    _banner("5/5 done")
    log.info("Recommended threshold: %.2f", result["recommended_threshold"])
    if "int8" in export_summary["results"]:
        log.info("INT8 model: %.1f KB", export_summary["results"]["int8"]["size_kb"])
    log.info("Artifacts in: %s", cfg.paths.output_dir)
    log.info("Try it:  python test_mic.py")
    return {"evaluation": result, "export": export_summary}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tts", choices=["piper", "pyttsx3", "silence"], default=None)
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--preprocess", action="store_true",
                        help="Also build the feature cache (optional).")
    parser.add_argument("--arch", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    if args.arch:
        cfg.model.architecture = args.arch
    setup_logging(cfg.logging.level)
    run_all(cfg, do_generate=not args.skip_generate,
            do_preprocess=args.preprocess, tts=args.tts)


if __name__ == "__main__":
    main()
