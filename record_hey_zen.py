#!/usr/bin/env python
"""
Record "Hey Zen" wake-word samples on this laptop.

This is a STANDALONE script — you do not need any other files. It records short
clips from your microphone and saves them as 16 kHz mono WAV files in a folder
called "hey_zen_samples" next to this script. When you're done, zip that folder
and send it back.

--------------------------------------------------------------------------------
SETUP (run once):
    pip install sounddevice numpy

    (Linux only, if you get a PortAudio error:  sudo apt install libportaudio2)

RUN:
    python record_hey_zen.py                 # records 50 "Hey Zen" clips
    python record_hey_zen.py --name alice    # tag files with your name
    python record_hey_zen.py --count 80
    python record_hey_zen.py --list-devices  # if it uses the wrong microphone
    python record_hey_zen.py --device 2      # pick a microphone by number

HOW IT WORKS:
    Press ENTER, then say "Hey Zen" once. It records ~1.5 seconds.
    Type  r  + ENTER to redo the last clip, or  q  + ENTER to finish.
    Speak naturally and vary it: normal, fast, slow, soft, loud, different
    distances from the mic. Variety makes the model better.
--------------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000          # matches the training pipeline (do not change)
CLIP_SECONDS = 1.5
OUT_DIRNAME = "hey_zen_samples"
LEAD_IN_SECONDS = 0.4        # tiny pause after ENTER so the first word isn't clipped


def save_wav_int16(path: Path, audio_f32: np.ndarray, sr: int) -> None:
    """Write a mono float32 [-1,1] signal as a 16-bit PCM WAV (stdlib only)."""
    clipped = np.clip(audio_f32, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")  # little-endian int16
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def peak_normalize(audio: np.ndarray, peak: float = 0.95, floor: float = 0.02) -> np.ndarray:
    m = float(np.max(np.abs(audio))) if audio.size else 0.0
    return (audio * (peak / m)).astype(np.float32) if m > floor else audio.astype(np.float32)


def next_index(directory: Path, prefix: str) -> int:
    return len(list(directory.glob(f"{prefix}*.wav")))


def record(args: argparse.Namespace) -> None:
    import sounddevice as sd  # imported here so --list-devices/--help work without a mic

    out_dir = Path(__file__).resolve().parent / OUT_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"heyzen_{args.name}_" if args.name else "heyzen_"
    start = next_index(out_dir, prefix)
    n_samples = int(args.seconds * SAMPLE_RATE)

    device = args.device
    if device is not None and str(device).lstrip("-").isdigit():
        device = int(device)

    print(f'\n  Phrase to say : "{args.phrase}"')
    print(f"  Saving to     : {out_dir}")
    print(f"  Goal          : {args.count} clips of {args.seconds:.1f}s each")
    print("\n  Press ENTER to record one clip.   r = redo last,   q = quit.\n")

    made = 0
    last_path: Path | None = None
    try:
        i = 0
        while i < args.count:
            ans = input(f"  [{i + 1}/{args.count}] ENTER=record  r=redo  q=quit > ").strip().lower()
            if ans in ("q", "quit"):
                break
            if ans in ("r", "redo") and last_path is not None:
                last_path.unlink(missing_ok=True)
                made -= 1
                print("     (removed last clip, re-recording)")

            sd.sleep(int(LEAD_IN_SECONDS * 1000))
            print("     >>> RECORDING — say it now!", end="", flush=True)
            audio = sd.rec(n_samples, samplerate=SAMPLE_RATE, channels=1,
                           dtype="float32", device=device)
            sd.wait()
            audio = audio[:, 0]

            raw_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            save_wav_int16(out_dir / f"{prefix}{start + made:04d}.wav",
                           peak_normalize(audio), SAMPLE_RATE)
            last_path = out_dir / f"{prefix}{start + made:04d}.wav"
            warn = "   (!! very quiet — move closer or speak up)" if raw_peak < 0.05 else ""
            print(f"   saved {last_path.name}{warn}")
            made += 1
            i = made
    except KeyboardInterrupt:
        print()

    print(f"\n  Done — {made} clip(s) saved in:\n    {out_dir}")
    print("  Please ZIP that folder and send it back. Thank you!\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record 'Hey Zen' samples (standalone).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--name", default="", help="Your name/tag (keeps filenames unique).")
    parser.add_argument("--count", type=int, default=50, help="How many clips to record.")
    parser.add_argument("--phrase", default="Hey Zen", help="Phrase to say.")
    parser.add_argument("--seconds", type=float, default=CLIP_SECONDS, help="Seconds per clip.")
    parser.add_argument("--device", default=None, help="Microphone index or name substring.")
    parser.add_argument("--list-devices", action="store_true", help="List microphones and exit.")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return

    record(args)


if __name__ == "__main__":
    main()
