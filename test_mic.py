#!/usr/bin/env python
"""CLI: test the trained wake-word model live from the laptop microphone.

A 1.5 s window slides over the mic input; inference runs every ``mic_test.hop_ms``
and prints a rolling score, firing when the score stays above the threshold for
``mic_test.trigger_consecutive`` windows (with a refractory gap).

Examples
--------
    python test_mic.py                       # live mic, default model + threshold
    python test_mic.py --threshold 0.7
    python test_mic.py --model output/hey_zen_quantized.tflite   # test the INT8 model
    python test_mic.py --wav some_recording.wav                  # score a file
    python test_mic.py --self-test                               # no mic; synthetic checks
    python test_mic.py --list-devices
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from common import get_logger, load_config, setup_logging
from inference import Predictor, default_model_path
from preprocessing.audio_io import load_audio, ms_to_samples

log = get_logger("mic")


def _resolve_model(cfg, model_arg):
    return model_arg if model_arg else str(default_model_path(cfg))


def self_test(cfg, predictor: Predictor, threshold: float) -> None:
    sr = int(cfg.audio.sample_rate)
    n = predictor.clip_n
    rng = np.random.default_rng(0)
    cases = {
        "silence": np.zeros(n, np.float32),
        "white_noise": (0.1 * rng.standard_normal(n)).astype(np.float32),
        "tone_300hz": (0.3 * np.sin(2 * np.pi * 300 * np.arange(n) / sr)).astype(np.float32),
    }
    log.info("Self-test (model=%s, threshold=%.2f):", predictor.model_path.name, threshold)
    for name, wav in cases.items():
        p = predictor.predict(wav)
        flag = "  <- DETECT" if p >= threshold else ""
        print(f"  {name:12s} p={p:.3f}{flag}")


def score_wav(cfg, predictor: Predictor, path: str, threshold: float) -> None:
    audio, _ = load_audio(path, target_sr=int(cfg.audio.sample_rate), mono=True)
    p = predictor.predict(audio)
    flag = "DETECTED" if p >= threshold else "no"
    print(f"{path}: p={p:.3f} -> {flag} (threshold {threshold:.2f})")


def run_mic(cfg, predictor: Predictor, threshold: float, device) -> None:
    import queue

    import sounddevice as sd

    sr = int(cfg.audio.sample_rate)
    clip_n = predictor.clip_n
    hop_n = ms_to_samples(cfg.mic_test.hop_ms, sr)
    trigger = int(cfg.mic_test.trigger_consecutive)
    refractory_ms = float(cfg.mic_test.refractory_ms)

    audio_q: "queue.Queue[np.ndarray]" = queue.Queue()

    def callback(indata, frames, time_info, status):  # runs on audio thread
        if status:
            log.debug("audio status: %s", status)
        audio_q.put(indata[:, 0].copy())

    ring = np.zeros(clip_n, dtype=np.float32)
    consecutive = 0
    last_fire = 0.0

    log.info("Listening for '%s' (model=%s, threshold=%.2f, hop=%dms). Ctrl+C to stop.",
             cfg.wakeword, predictor.model_path.name, threshold, int(cfg.mic_test.hop_ms))

    with sd.InputStream(samplerate=sr, channels=1, blocksize=hop_n,
                        dtype="float32", device=device, callback=callback):
        try:
            while True:
                block = audio_q.get()
                if len(block) < clip_n:
                    ring = np.concatenate([ring[len(block):], block])
                else:
                    ring = block[-clip_n:]

                prob = predictor.predict(ring)
                now = time.time()
                fired = False
                if prob >= threshold:
                    consecutive += 1
                    if consecutive >= trigger and (now - last_fire) * 1000 >= refractory_ms:
                        fired, last_fire, consecutive = True, now, 0
                else:
                    consecutive = 0

                width = 30
                fill = int(max(0.0, min(1.0, prob)) * width)
                bar = "#" * fill + "-" * (width - fill)
                sys.stdout.write(f"\r[{bar}] {prob:0.2f} (thr {threshold:.2f})   ")
                sys.stdout.flush()
                if fired:
                    sys.stdout.write(f"\n*** DETECTED '{cfg.wakeword}'  p={prob:.2f} ***\n")
                    sys.stdout.flush()
        except KeyboardInterrupt:
            print()
            log.info("stopped.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model", default=None, help=".keras or .tflite (default: auto).")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--device", default=None, help="Input device index or name substring.")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic checks, no mic.")
    parser.add_argument("--wav", default=None, help="Score a single WAV file, then exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return

    cfg = load_config(args.config, smoke=args.smoke)
    setup_logging(cfg.logging.level)
    predictor = Predictor(cfg, _resolve_model(cfg, args.model))
    threshold = args.threshold if args.threshold is not None else float(cfg.mic_test.threshold)

    device = args.device
    if device is not None and device.lstrip("-").isdigit():
        device = int(device)

    if args.self_test:
        self_test(cfg, predictor, threshold)
    elif args.wav:
        score_wav(cfg, predictor, args.wav, threshold)
    else:
        run_mic(cfg, predictor, threshold, device)


if __name__ == "__main__":
    main()
