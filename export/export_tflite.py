"""Export the trained Keras model to TFLite (float32 + full-integer INT8).

Outputs (under ``output/``):
  * ``hey_zen.tflite``            — float32
  * ``hey_zen_quantized.tflite``  — full-integer INT8 (int8 in/out)
  * ``labels.txt``
  * ``export_report.md``          — size / arena-RAM / MAC + latency estimates
  * ``hey_zen_quantized_model.h`` — optional C array for embedding

Keras 3 models are converted via a SavedModel intermediate, which is the most
reliable path for the TFLite converter.
"""

from __future__ import annotations

import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from common import ensure_dir, get_logger
from preprocessing.audio_io import load_audio
from preprocessing.features import FeatureExtractor

log = get_logger("export")

__all__ = ["export", "write_labels", "count_macs", "representative_dataset"]

# Rough ESP32-S3 INT8 throughput with ESP-NN SIMD kernels. Used only for a
# ballpark on-device latency; always verify on real hardware.
ESP32S3_MACS_PER_SEC = 100_000_000.0


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def wakeword_slug(wakeword: str) -> str:
    return re.sub(r"\W+", "_", wakeword.strip().lower()).strip("_") or "wakeword"


def write_labels(cfg: Any, path: str | Path) -> str:
    """Write a 2-line labels file; the model outputs P(line 2)."""
    slug = wakeword_slug(cfg.wakeword)
    Path(path).write_text(f"negative\n{slug}\n", encoding="utf-8")
    return slug


# --------------------------------------------------------------------------- #
# Representative dataset (for INT8 calibration)
# --------------------------------------------------------------------------- #
def representative_dataset(cfg: Any, n: int) -> Callable:
    """Build a representative-data generator from real training clips.

    Falls back to random noise (with a warning) if the manifest is unavailable,
    so export still runs for smoke tests.
    """
    from common import read_manifest, resolve_clip_path, rows_for_split

    extractor = FeatureExtractor(cfg)
    sr = int(cfg.audio.sample_rate)
    try:
        rows = rows_for_split(read_manifest(cfg), "train") or read_manifest(cfg)
    except Exception:
        rows = []
    if not rows:
        log.warning("No manifest clips for INT8 calibration; using random noise "
                    "(calibration will be poor — re-export after training on real data).")
    rng = np.random.default_rng(int(cfg.get("seed", 1337)))

    def gen():
        count = 0
        for row in rows:
            if count >= n:
                break
            try:
                audio, _ = load_audio(resolve_clip_path(cfg, row["path"]), target_sr=sr)
            except Exception:
                continue
            yield [extractor(audio)[None].astype(np.float32)]
            count += 1
        while count < n:  # top up if too few real clips
            yield [rng.standard_normal((1, *extractor.output_shape)).astype(np.float32)]
            count += 1

    return gen


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #
def _to_saved_model(model, tmpdir: str) -> str:
    saved = Path(tmpdir) / "saved_model"
    model.export(str(saved))  # Keras 3 inference SavedModel
    return str(saved)


def _convert_float(saved_model_dir: str) -> bytes:
    import tensorflow as tf

    return tf.lite.TFLiteConverter.from_saved_model(saved_model_dir).convert()


def _convert_int8(saved_model_dir: str, rep_gen: Callable) -> bytes:
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #
def count_macs(model) -> int:
    """Best-effort multiply-accumulate count across conv/dense layers."""
    total = 0
    for layer in model.layers:
        try:
            cls = layer.__class__.__name__
            out = tuple(layer.output.shape)
            if cls == "Conv2D":
                _, ho, wo, f = out
                kh, kw = layer.kernel_size
                cin = int(layer.input.shape[-1])
                total += int(ho) * int(wo) * int(f) * kh * kw * cin
            elif cls == "DepthwiseConv2D":
                _, ho, wo, c = out
                kh, kw = layer.kernel_size
                total += int(ho) * int(wo) * int(c) * kh * kw
            elif cls == "Dense":
                total += int(out[-1]) * int(layer.input.shape[-1])
        except Exception:
            continue
    return int(total)


def estimate_arena_kb(tflite_bytes: bytes) -> float:
    """Rough activation working-set estimate (two largest tensors). Confirm on device."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    sizes = []
    for d in interp.get_tensor_details():
        shape = d.get("shape")
        if shape is None or len(shape) == 0:
            continue
        sizes.append(int(np.prod(shape)) * np.dtype(d["dtype"]).itemsize)
    sizes.sort(reverse=True)
    return sum(sizes[:2]) / 1024.0 if sizes else 0.0


def measure_latency_ms(tflite_bytes: bytes, runs: int = 50) -> float:
    """Average desktop interpreter latency (informational, not the ESP32 number)."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    shape, dtype = inp["shape"], inp["dtype"]
    if np.issubdtype(dtype, np.integer):
        x = np.random.randint(-128, 128, size=shape).astype(dtype)
    else:
        x = np.random.randn(*shape).astype(dtype)
    for _ in range(5):  # warmup
        interp.set_tensor(inp["index"], x)
        interp.invoke()
    start = time.perf_counter()
    for _ in range(runs):
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        interp.get_tensor(out["index"])
    return (time.perf_counter() - start) / runs * 1000.0


# --------------------------------------------------------------------------- #
# C array (optional)
# --------------------------------------------------------------------------- #
def write_c_array(data: bytes, var_name: str, path: str | Path) -> None:
    lines = [f"// Auto-generated. {len(data)} bytes.",
             "#include <cstdint>", "",
             f"const unsigned int {var_name}_len = {len(data)};",
             f"alignas(8) const unsigned char {var_name}[] = {{"]
    for i in range(0, len(data), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 12])
        lines.append(f"  {chunk},")
    lines.append("};")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _render_report(cfg: Any, results: dict[str, dict], macs: int, slug: str) -> str:
    L = ["# Export report: " + repr(cfg.wakeword), "",
         f"- Architecture: {cfg.model.architecture}",
         f"- Feature input: {FeatureExtractor(cfg).output_shape} ({cfg.features.backend})",
         f"- Labels: `negative`, `{slug}` (model outputs P(`{slug}`))",
         f"- MAC/inference: {macs:,}",
         ""]
    if macs:
        esp_ms = macs / ESP32S3_MACS_PER_SEC * 1000.0
        L.append(f"- Rough ESP32-S3 latency: ~{esp_ms:.1f} ms "
                 f"(assumes {ESP32S3_MACS_PER_SEC/1e6:.0f} MMAC/s with ESP-NN; verify on device).")
        L.append("")
    L += ["## Artifacts", "",
          "| model | file | size | est. arena RAM | desktop latency |",
          "|---|---|---|---|---|"]
    for kind, r in results.items():
        L.append(f"| {kind} | `{r['file']}` | {r['size_kb']:.1f} KB | "
                 f"~{r['arena_kb']:.1f} KB | {r['latency_ms']:.2f} ms |")
    L.append("")
    if "int8" in results:
        size = results["int8"]["size_kb"]
        verdict = "OK (<250 KB target)" if size < 250 else (
            "within 500 KB ceiling" if size < 500 else "OVER 500 KB ceiling")
        L.append(f"**INT8 size: {size:.1f} KB - {verdict}.**")
        L.append("")
    L.append("Arena RAM is a rough activation-working-set estimate; size the TFLM "
             "tensor arena from on-device `arena_used_bytes()` and add headroom.")
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def export(cfg: Any, model_path: str | Path | None = None, do_float: bool = True,
           do_int8: bool = True, c_array: bool | None = None) -> dict[str, Any]:
    from tensorflow import keras

    out_dir = ensure_dir(cfg.paths.output_dir)
    model_path = Path(model_path) if model_path else out_dir / "model.keras"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}. Train first.")
    if c_array is None:
        c_array = bool(cfg.export.emit_c_array)

    model = keras.models.load_model(model_path)
    macs = count_macs(model)
    results: dict[str, dict] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        saved_model = _to_saved_model(model, tmpdir)

        if do_float and bool(cfg.export.float32):
            data = _convert_float(saved_model)
            path = out_dir / "hey_zen.tflite"
            path.write_bytes(data)
            results["float32"] = {
                "file": path.name, "size_kb": len(data) / 1024.0,
                "arena_kb": estimate_arena_kb(data), "latency_ms": measure_latency_ms(data),
            }
            log.info("float32 -> %s (%.1f KB)", path.name, len(data) / 1024.0)

        if do_int8 and bool(cfg.export.int8):
            rep = representative_dataset(cfg, int(cfg.export.representative_samples))
            data = _convert_int8(saved_model, rep)
            path = out_dir / "hey_zen_quantized.tflite"
            path.write_bytes(data)
            results["int8"] = {
                "file": path.name, "size_kb": len(data) / 1024.0,
                "arena_kb": estimate_arena_kb(data), "latency_ms": measure_latency_ms(data),
            }
            log.info("int8 -> %s (%.1f KB)", path.name, len(data) / 1024.0)
            if c_array:
                header = out_dir / "hey_zen_quantized_model.h"
                write_c_array(data, "g_hey_zen_model", header)
                log.info("C array -> %s", header.name)

    slug = write_labels(cfg, out_dir / "labels.txt")
    report = _render_report(cfg, results, macs, slug)
    (out_dir / "export_report.md").write_text(report, encoding="utf-8")
    log.info("labels -> labels.txt, report -> export_report.md")
    for kind, r in results.items():
        log.info("  %-7s %.1f KB | arena ~%.1f KB | %.2f ms (desktop)",
                 kind, r["size_kb"], r["arena_kb"], r["latency_ms"])
    return {"results": results, "macs": macs, "slug": slug}
