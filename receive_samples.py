#!/usr/bin/env python
"""Receive on-device "Hey Zen" clips from the ESP32-S3 sampler over serial.

Pairs with the firmware's heyzen_sampler (build with HEYZEN_SAMPLER_ENABLE=1).
Each ENTER records ~1.5 s from the *device* mic (the exact AFE audio the model
sees) and saves it as 16 kHz mono WAV into dataset/<label>/recorded/, ready for
`generate_dataset.py` to fold into a refinement retrain.

Setup (once):
    pip install pyserial

Run (close the IDF monitor first — the COM port is exclusive):
    python receive_samples.py --port COM3 --name dev --count 60
    python receive_samples.py --port COM3 --label hard_negative --phrase "hey ben"
"""

from __future__ import annotations

import argparse
import base64
import time
import wave
from pathlib import Path

import serial  # pip install pyserial

SAMPLE_RATE = 16000


def _next_index(directory: Path, prefix: str) -> int:
    return len(list(directory.glob(f"{prefix}*.wav")))


def _read_frame(ser: serial.Serial, deadline_s: float = 22.0):
    """Read in big blocks until a complete 'HZS <n> <base64>' frame; return PCM.

    Block reads (not byte-by-byte) keep up with the fast USB burst so the OS serial
    buffer doesn't overflow and drop bytes. Returns None on timeout / short frame.
    """
    saved_timeout = ser.timeout
    ser.timeout = 0.5
    buf = bytearray()
    end = time.time() + deadline_s
    try:
        while time.time() < end:
            chunk = ser.read(8192)
            if chunk:
                buf += chunk
            while b"\n" in buf:
                line, _, rest = buf.partition(b"\n")
                buf = bytearray(rest)
                line = line.strip()
                if not line:
                    continue
                if not line.startswith(b"HZS "):
                    print("    dev>", line.decode("ascii", "replace")[:100])
                    continue
                parts = line.split(b" ", 2)
                if len(parts) != 3 or not parts[1].isdigit():
                    continue
                n = int(parts[1])
                try:
                    pcm = base64.b64decode(parts[2])
                except Exception:
                    pcm = b""
                if len(pcm) == n * 2:
                    return pcm
                print(f"  (incomplete frame {len(pcm)}/{n * 2} bytes — press ENTER to retry)")
                return None
        return None
    finally:
        ser.timeout = saved_timeout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="Serial port, e.g. COM3 or /dev/ttyACM0.")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--name", default="dev", help="Tag for filenames (keeps them unique).")
    ap.add_argument("--label", choices=["positive", "hard_negative"], default="positive")
    ap.add_argument("--phrase", default="Hey Zen", help="Reminder of what to say.")
    ap.add_argument("--out", default=None, help="Output dir (default dataset/<label>/recorded).")
    ap.add_argument("--dtr", action="store_true",
                    help="Assert DTR on open. Try this if the device never receives 'r' "
                         "(native USB-Serial/JTAG may need it; it does NOT reset that port).")
    ap.add_argument("--rts", action="store_true", help="Assert RTS on open.")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (
        Path(__file__).resolve().parent / "dataset" / args.label / "recorded")
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"heyzen_{args.name}_"
    start = _next_index(out_dir, prefix)

    print(f"Opening {args.port} @ {args.baud} (no DTR/RTS reset) ...")
    ser = serial.Serial()
    ser.port = args.port
    ser.baudrate = args.baud
    ser.timeout = 20
    # The ESP32-S3 USB-Serial/JTAG (and the UART auto-reset circuit) treat DTR/RTS
    # as reset + boot strobes. pyserial asserts them on open, which reboots the
    # board mid-read -> "ClearCommError ... does not recognize the command". Keep
    # both lines deasserted so the running firmware is left alone.
    ser.dtr = args.dtr
    ser.rts = args.rts
    try:
        ser.open()
    except Exception as exc:
        raise SystemExit(
            f"Could not open {args.port}: {exc}\n"
            "  * Close the IDF monitor / any other program holding the port.\n"
            "  * If Device Manager shows a second COM port (USB-UART bridge), use that."
        )
    with ser:
        try:
            ser.set_buffer_size(rx_size=1 << 18, tx_size=4096)  # 256 KB OS RX buffer
        except Exception:
            pass
        time.sleep(0.3)
        ser.reset_input_buffer()
        # Drain leftover boot output until the port goes quiet, so it can't collide
        # with the first captured frame. (HZS_READY is a one-shot banner.)
        ser.timeout = 0.3
        for _ in range(10):
            if not ser.read(8192):
                break
        ser.timeout = 20

        print(f'\n  Press ENTER, then say "{args.phrase}".   r = redo last,  q = quit')
        print(f"  Saving to: {out_dir}\n")
        made = 0
        last_path = None
        try:
            while made < args.count:
                ans = input(f"  [{made + 1}/{args.count}] ENTER=record  r=redo  q=quit > ").strip().lower()
                if ans in ("q", "quit"):
                    break
                if ans in ("r", "redo") and last_path is not None:
                    last_path.unlink(missing_ok=True)
                    made -= 1
                    print("     (removed last; re-recording)")

                print("     get ready...", end="", flush=True)
                time.sleep(0.7)
                ser.reset_input_buffer()
                ser.write(b"r\n")
                ser.flush()
                print(" SAY NOW!", end="", flush=True)
                pcm = _read_frame(ser)
                if pcm is None:
                    print("  TIMEOUT — no frame (sampler firmware flashed & not rebooting?)")
                    continue
                path = out_dir / f"{prefix}{start + made:04d}.wav"
                with wave.open(str(path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SAMPLE_RATE)
                    w.writeframes(pcm)
                last_path = path
                print(f"  saved {path.name}  ({len(pcm) // 2} samples)")
                made += 1
        except KeyboardInterrupt:
            print()

    print(f"\nDone — {made} clip(s) in {out_dir}")
    print("Next: re-fold them in and retrain (see notes).")


if __name__ == "__main__":
    main()
