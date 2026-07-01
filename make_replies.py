#!/usr/bin/env python
"""Generate Piper voice replies for the ESP32-S3 thermostat as C arrays.

Reuses the same Piper setup as datagen (piper/piper.exe + a voice in
piper/voices). For each reply it synthesises a WAV, reads its 16-bit PCM, and
emits tts_clips.h / tts_clips.c for the firmware. No resampling: the clips keep
Piper's native rate and the firmware plays them at that rate.

Run (writes straight into the ESP project's main/):
    python make_replies.py --out-dir "C:/Users/youse/Documents/vscode projects/LSM/lsmTEMP/main"

Options:
    --voice  en_US-ryan-high   (default; a US male voice — try en_US-lessac-medium too)
    --gain   1.0               (amplitude scale, clipped to int16)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np


def play_wav(path: Path) -> None:
    """Play a WAV through the laptop's default output (debug preview, Windows)."""
    try:
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME)   # blocking
    except Exception as exc:
        print(f"    (couldn't play on this machine: {exc})")

ROOT = Path(__file__).resolve().parent
PIPER = ROOT / "piper" / "piper.exe"
VOICES = ROOT / "piper" / "voices"

# enum name, spoken text. Order defines the tts_clip_t enum values.
REPLIES = [
    ("TTS_YES",   "Howdy friend, How can i help you?"),
    ("TTS_HEAT",  "You got it, warming things up."),
    ("TTS_COOL",  "Sure thing, cooling it down."),
    ("TTS_OFF",   "Alright, I'll shut it off."),
    ("TTS_SET72", "No problem, setting it to seventy two."),
    ("TTS_UP",    "Okay, nudging the temperature up."),
    ("TTS_DOWN",  "Okay, bringing the temperature down."),
]


def synth(text: str, voice_onnx: Path, out_wav: Path, length_scale: float = 1.05) -> None:
    cmd = [str(PIPER), "-m", str(voice_onnx), "-f", str(out_wav),
           "--length_scale", f"{length_scale:.3f}"]
    p = subprocess.run(cmd, input=text.encode("utf-8"),
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if p.returncode != 0 or not out_wav.is_file():
        sys.exit(f"piper failed for '{text}': {p.stderr.decode('utf-8', 'ignore')[:300]}")


def read_wav_i16(path: Path):
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            sys.exit("expected 16-bit WAV from Piper")
        ch, sr = w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    a = np.frombuffer(raw, dtype="<i2")
    if ch == 2:                       # fold to mono if a stereo voice ever shows up
        a = a.reshape(-1, 2).mean(axis=1).astype(np.int16)
    return a, sr


def downsample(pcm: np.ndarray, native_rate: int, target_rate: int):
    """Integer-factor decimation (with averaging) toward target_rate.

    The firmware's PWM output can't clock fast sample rates, so for that path we
    drop to ~8 kHz (plenty for voice). target_rate <= 0 keeps the native rate.
    """
    if target_rate <= 0 or target_rate >= native_rate:
        return pcm, native_rate
    factor = max(1, round(native_rate / target_rate))
    if factor == 1:
        return pcm, native_rate
    n = (len(pcm) // factor) * factor
    ds = pcm[:n].astype(np.float32).reshape(-1, factor).mean(axis=1)
    return np.clip(ds, -32768, 32767).astype(np.int16), native_rate // factor


def emit_c_array(name: str, pcm: np.ndarray) -> str:
    rows = []
    for i in range(0, len(pcm), 16):
        rows.append("    " + ", ".join(str(int(x)) for x in pcm[i:i + 16]) + ",")
    return (f"static const int16_t {name.lower()}_pcm[] = {{\n"
            + "\n".join(rows) + "\n};\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="en_US-ryan-high")
    ap.add_argument("--out-dir", default=str(ROOT / "output" / "tts"))
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--rate", type=int, default=0,
                    help="downsample clips to ~this rate for the PWM path (e.g. 8000); 0 = native")
    ap.add_argument("--play", action="store_true",
                    help="play each reply through the laptop speakers as it's made (debug)")
    ap.add_argument("--length-scale", type=float, default=1.05,
                    help="Piper speaking pace; >1 = slower/calmer/warmer, <1 = faster")
    ap.add_argument("--save-wav", action="store_true",
                    help="also save each reply as a shareable .wav (default dir: output/replies)")
    ap.add_argument("--wav-dir", default=None,
                    help="where to write the .wav files (implies --save-wav)")
    args = ap.parse_args()

    voice = VOICES / (args.voice + ".onnx")
    if not voice.is_file():
        sys.exit(f"voice not found: {voice}\nAvailable: "
                 + ", ".join(p.stem for p in VOICES.glob('*.onnx')))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_wav = args.save_wav or args.wav_dir is not None
    wav_dir = Path(args.wav_dir) if args.wav_dir else (ROOT / "output" / "replies")
    if save_wav:
        wav_dir.mkdir(parents=True, exist_ok=True)

    clips = []
    rate = None
    with tempfile.TemporaryDirectory() as td:
        for name, text in REPLIES:
            wav = Path(td) / f"{name}.wav"
            synth(text, voice, wav, args.length_scale)
            pcm, sr = read_wav_i16(wav)
            pcm, sr = downsample(pcm, sr, args.rate)
            rate = rate or sr
            if sr != rate:
                sys.exit("inconsistent sample rates between clips")
            if args.gain != 1.0:
                pcm = np.clip(pcm.astype(np.float32) * args.gain, -32768, 32767).astype(np.int16)
            clips.append((name, text, pcm))
            print(f"  {name:9s} '{text}'  -> {len(pcm):6d} samples ({len(pcm)/sr:.2f}s)")
            if save_wav:
                shutil.copyfile(wav, wav_dir / f"{name[4:].lower()}.wav")
            if args.play:
                play_wav(wav)
                time.sleep(0.3)   # small gap so back-to-back clips are distinct

    enum_body = "\n".join(f"    {n}," for n, _, _ in clips)
    h = [
        "// Auto-generated by make_replies.py -- Piper voice replies.",
        "#pragma once",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "",
        f"#define TTS_SAMPLE_RATE {rate}",
        "",
        "typedef enum {",
        enum_body,
        "    TTS_COUNT",
        "} tts_clip_t;",
        "",
        "typedef struct { const int16_t *pcm; size_t len; } tts_clip_info_t;",
        "extern const tts_clip_info_t g_tts_clips[TTS_COUNT];",
        "",
    ]
    (out_dir / "tts_clips.h").write_text("\n".join(h), encoding="utf-8")

    parts = ['#include "tts_clips.h"\n']
    for n, t, pcm in clips:
        parts.append(f'// "{t}"\n' + emit_c_array(n, pcm))
    table = "\n".join(
        f"    {{ {n.lower()}_pcm, sizeof({n.lower()}_pcm) / sizeof(int16_t) }},"
        for n, _, _ in clips)
    parts.append(f"const tts_clip_info_t g_tts_clips[TTS_COUNT] = {{\n{table}\n}};\n")
    (out_dir / "tts_clips.c").write_text("\n".join(parts), encoding="utf-8")

    print(f"\nWrote tts_clips.h / tts_clips.c to {out_dir}  (voice={args.voice}, {rate} Hz)")
    if save_wav:
        print(f"Saved {len(clips)} .wav file(s) to {wav_dir}")


if __name__ == "__main__":
    main()
