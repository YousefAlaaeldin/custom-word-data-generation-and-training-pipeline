"""Tests for Step 8: TFLite export (labels fast; conversion end-to-end slow)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common import load_config
from export.export_tflite import wakeword_slug, write_labels


# --------------------------- fast (no TensorFlow) --------------------------- #
def test_wakeword_slug():
    assert wakeword_slug("hey zen") == "hey_zen"
    assert wakeword_slug("  Hey  Zen!! ") == "hey_zen"


def test_write_labels(tmp_path: Path):
    cfg = load_config()
    path = tmp_path / "labels.txt"
    slug = write_labels(cfg, path)
    assert slug == "hey_zen"
    assert path.read_text(encoding="utf-8").splitlines() == ["negative", "hey_zen"]


# ------------------------------ slow (TF) ----------------------------------- #
@pytest.mark.slow
def test_export_end_to_end(tmp_path: Path):
    import tensorflow as tf

    from export.export_tflite import count_macs, export
    from models import build_model

    cfg = load_config(smoke=True)  # representative_samples=10
    cfg.paths.output_dir = str(tmp_path / "output")
    cfg.paths.manifest = str(tmp_path / "dataset" / "manifest.csv")  # absent -> random calib

    out = Path(cfg.paths.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(cfg)
    assert count_macs(model) > 0
    model.save(out / "model.keras")

    summary = export(cfg, c_array=True)

    float_path = out / "hey_zen.tflite"
    int8_path = out / "hey_zen_quantized.tflite"
    assert float_path.is_file()
    assert int8_path.is_file()
    assert (out / "labels.txt").is_file()
    assert (out / "export_report.md").is_file()
    assert (out / "hey_zen_quantized_model.h").is_file()

    int8_kb = summary["results"]["int8"]["size_kb"]
    assert int8_kb < 500.0  # ceiling from the spec

    # INT8 model loads, has int8 I/O, and runs a forward pass.
    interp = tf.lite.Interpreter(model_content=int8_path.read_bytes())
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    assert inp["dtype"] == np.int8
    x = np.random.randint(-128, 128, size=inp["shape"]).astype(np.int8)
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    out_det = interp.get_output_details()[0]
    assert interp.get_tensor(out_det["index"]).size == 1
