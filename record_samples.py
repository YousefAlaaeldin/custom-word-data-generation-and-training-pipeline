#!/usr/bin/env python
"""CLI: record real speech samples from the laptop mic into the dataset.

Real recordings of your own voice are the biggest lever for live accuracy — a
model trained only on TTS rarely fires reliably on a real person. Recordings go
to ``dataset/<label>/recorded/`` and are picked up automatically the next time
you run ``generate_dataset.py`` (mixed in with the synthesised samples).

Examples
--------
    python record_samples.py --count 50                      # 50 "hey zen" positives
    python record_samples.py --count 30 --label hard_negative --phrase "hey ben"
    python record_samples.py --list-devices
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from common import ensure_dir, get_logger, load_config, setup_logging
from preprocessing.audio_io import peak_normalize, save_wav_pcm16

log = get_logger("record")


def _next_index(directory: Path) -> int:
    existing = list(directory.glob("rec_*.wav"))
    return len(existing)


def record(cfg, count, label, seconds, gap, device, auto=False) -> None:
    import sounddevice as sd

    sr = int(cfg.audio.sample_rate)
    base = {"positive": cfg.paths.positive_dir,
            "hard_negative": cfg.paths.hard_negative_dir}[label]
    out_dir = ensure_dir(Path(base) / "recorded")
    start = _next_index(out_dir)
    n_samples = int(seconds * sr)

    print(f"\nRecording up to {count} '{label}' clip(s) of {seconds:.1f}s each -> {out_dir}")
    if auto:
        print("Auto mode: records one clip every few seconds. Ctrl+C to stop.\n")
    else:
        print("Press Enter to record each clip.  'r' = redo last,  'q' = finish.\n")

    made = 0
    last_path = None
    try:
        i = 0
        while i < count:
            if auto:
                print(f"[{i + 1}/{count}] get ready...", end="", flush=True)
                time.sleep(gap)
            else:
                ans = input(f"[{i + 1}/{count}] Enter=record  r=redo  q=quit > ").strip().lower()
                if ans in ("q", "quit"):
                    break
                if ans in ("r", "redo") and last_path is not None:
                    last_path.unlink(missing_ok=True)
                    made -= 1
                    print(f"   removed {last_path.name}; re-recording it...")

            print("  RECORD now! ", end="", flush=True)
            audio = sd.rec(n_samples, samplerate=sr, channels=1,
                           dtype="float32", device=device)
            sd.wait()
            audio = peak_normalize(audio[:, 0], 0.95)
            path = out_dir / f"rec_{start + made:05d}.wav"
            save_wav_pcm16(path, audio, sr)
            last_path = path
            peak = float(np.max(np.abs(audio)))
            warn = "  (!! very quiet — move closer / speak up)" if peak < 0.1 else ""
            print(f"saved {path.name}  peak {peak:.2f}{warn}")
            made += 1
            i = made  # so 'redo' (which decremented made) repeats the same slot
    except KeyboardInterrupt:
        print()
    log.info("Saved %d recording(s) to %s. Re-run generate_dataset.py to include them.",
             made, out_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--label", choices=["positive", "hard_negative"], default="positive")
    parser.add_argument("--phrase", default=None, help="Reminder of what to say (printed only).")
    parser.add_argument("--seconds", type=float, default=None,
                        help="Clip length (default: audio.clip_duration_ms).")
    parser.add_argument("--gap", type=float, default=0.8,
                        help="Pause before each record (auto mode only).")
    parser.add_argument("--auto", action="store_true",
                        help="Hands-free: record on a timer instead of waiting for Enter.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--list-devices", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return

    cfg = load_config(args.config)
    setup_logging(cfg.logging.level)
    seconds = args.seconds if args.seconds else cfg.audio.clip_duration_ms / 1000.0
    device = args.device
    if device is not None and device.lstrip("-").isdigit():
        device = int(device)
    phrase = args.phrase or (cfg.wakeword if args.label == "positive" else "the phrase")
    print(f"\n>>> Say: \"{phrase}\"")
    record(cfg, args.count, args.label, seconds, args.gap, device, auto=args.auto)


if __name__ == "__main__":
    main()
