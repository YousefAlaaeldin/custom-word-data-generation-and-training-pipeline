"""Tests for Step 7: threshold recommendation, report rendering, end-to-end."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common import load_config
from preprocessing.audio_io import save_wav_pcm16
from datagen.generate import Row, write_manifest
from evaluation.evaluate import (
    estimate_fp_per_hour,
    recommend_threshold,
    render_report,
)


# --------------------------- fast (no TensorFlow) --------------------------- #
def test_estimate_fp_per_hour():
    # 0.1% FPR, inference every 100 ms -> 36000 windows/hr -> 36 FP/hr
    assert abs(estimate_fp_per_hour(0.001, 100) - 36.0) < 1e-6


def test_recommend_threshold_on_separable_scores():
    cfg = load_config()
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    rec = recommend_threshold(y, p, cfg)
    assert "sweep" in rec and rec["sweep"]
    assert rec["recommended"]["recall"] == 1.0
    assert rec["recommended"]["fpr"] == 0.0
    assert "fp_per_hour" in rec["recommended"]


def test_render_report_has_sections_and_phrase_breakdown():
    cfg = load_config()
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    meta = [
        {"label": "negative", "text": "", "source": "import"},
        {"label": "hard_negative", "text": "hey ben", "source": "piper"},
        {"label": "positive", "text": "hey zen", "source": "piper"},
        {"label": "positive", "text": "hey zen", "source": "piper"},
    ]
    rec = recommend_threshold(y, p, cfg)
    md = render_report(cfg, Path("output/model.keras"), "test", y, p, meta, rec)
    for section in ("# Evaluation report", "Recommended threshold", "Overall metrics",
                    "Confusion matrix", "By category", "Threshold sweep"):
        assert section in md
    assert "hey ben" in md  # per-confusable-phrase breakdown


# ------------------------------ slow (TF) ----------------------------------- #
@pytest.mark.slow
def test_evaluate_end_to_end(tmp_path: Path):
    from evaluation.evaluate import evaluate
    from models import build_model

    cfg = load_config()
    cfg.paths._root = str(tmp_path)
    cfg.paths.output_dir = str(tmp_path / "output")
    cfg.paths.manifest = str(tmp_path / "dataset" / "manifest.csv")
    clip_dir = tmp_path / "dataset" / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    rows: list[Row] = []
    specs = [("positive", "hey zen"), ("positive", "hey zen"),
             ("hard_negative", "hey ben"), ("hard_negative", "hey jen"),
             ("negative", ""), ("negative", "")]
    for i, (label, text) in enumerate(specs):
        wav = clip_dir / f"c{i}.wav"
        save_wav_pcm16(wav, (0.2 * rng.standard_normal(24000)).astype(np.float32), 16000)
        rows.append(Row(wav.relative_to(tmp_path).as_posix(), label, "synth", "test", 1500, text))
    write_manifest(cfg, rows)

    # Save an (untrained) model where evaluate() expects it.
    out = Path(cfg.paths.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    build_model(cfg).save(out / "model.keras")

    result = evaluate(cfg, split="test")
    assert (out / "evaluation_report.md").is_file()
    assert (out / "plots" / "confusion_matrix.png").is_file()
    assert (out / "plots" / "threshold_sweep.png").is_file()
    assert 0.0 <= result["recommended_threshold"] <= 1.0
