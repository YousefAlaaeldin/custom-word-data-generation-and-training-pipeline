"""Tests for Step 2: audio I/O primitives and dataset generation.

TTS is forced to the Silence backend so these run without Piper or SAPI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from common import load_config
from preprocessing.audio_io import (
    fix_length,
    load_audio,
    ms_to_samples,
    peak_normalize,
    save_wav_pcm16,
)
from datagen.generate import (
    Row,
    assign_splits,
    generate_dataset,
    generate_speech_set,
    import_negatives,
    label_to_target,
    write_manifest,
    _load_existing_manifest,
)
from datagen.tts import SilenceTTS, build_tts


def make_cfg(tmp_path: Path):
    """Default config repointed entirely inside a temp dir with tiny targets."""
    cfg = load_config()
    root = tmp_path
    cfg.paths._root = str(root)
    cfg.paths.dataset_dir = str(root / "dataset")
    cfg.paths.positive_dir = str(root / "dataset" / "positive")
    cfg.paths.hard_negative_dir = str(root / "dataset" / "hard_negative")
    cfg.paths.negative_dir = str(root / "dataset" / "negative")
    cfg.paths.noise_dir = str(root / "dataset" / "noise")
    cfg.paths.output_dir = str(root / "output")
    cfg.paths.manifest = str(root / "dataset" / "manifest.csv")
    cfg.dataset.positive_target = 3
    cfg.dataset.hard_negative_target = 3
    cfg.dataset.negative_target = 4
    return cfg


# --------------------------------------------------------------------------- #
# audio_io primitives
# --------------------------------------------------------------------------- #
def test_ms_to_samples():
    assert ms_to_samples(1000, 16000) == 16000
    assert ms_to_samples(30, 16000) == 480
    assert ms_to_samples(1500, 16000) == 24000


def test_fix_length_pad_and_crop():
    rng = np.random.default_rng(0)
    short = np.ones(100, dtype=np.float32)
    padded = fix_length(short, 240, mode="center", rng=rng)
    assert padded.shape[0] == 240
    assert padded[:70].sum() == 0  # zero-padded on the left

    long = np.ones(500, dtype=np.float32)
    cropped = fix_length(long, 240, mode="center", rng=rng)
    assert cropped.shape[0] == 240


def test_save_load_roundtrip(tmp_path: Path):
    sr = 16000
    audio = (np.sin(2 * np.pi * 220 * np.arange(sr) / sr) * 0.5).astype(np.float32)
    path = tmp_path / "tone.wav"
    save_wav_pcm16(path, audio, sr)
    loaded, loaded_sr = load_audio(path, target_sr=sr)
    assert loaded_sr == sr
    assert loaded.shape[0] == sr
    assert np.max(np.abs(loaded - audio)) < 1e-3  # PCM-16 quantisation only


def test_load_audio_resamples(tmp_path: Path):
    audio = np.zeros(22050, dtype=np.float32)
    path = tmp_path / "z.wav"
    save_wav_pcm16(path, audio, 22050)
    loaded, sr = load_audio(path, target_sr=16000)
    assert sr == 16000
    assert abs(loaded.shape[0] - 16000) <= 2


def test_peak_normalize():
    audio = np.array([0.1, -0.2, 0.05], dtype=np.float32)
    out = peak_normalize(audio, 0.95)
    assert abs(np.max(np.abs(out)) - 0.95) < 1e-6


# --------------------------------------------------------------------------- #
# TTS
# --------------------------------------------------------------------------- #
def test_silence_tts_writes_wav(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    engine = build_tts(cfg, force="silence")
    assert isinstance(engine, SilenceTTS)
    out = tmp_path / "s.wav"
    assert engine.synthesize("hey zen", out)
    audio, sr = sf.read(str(out))
    assert sr == cfg.audio.sample_rate
    assert len(audio) > 0


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #
def test_generate_speech_set_counts_and_labels(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    rng = np.random.default_rng(1)
    engine = build_tts(cfg, rng=rng, force="silence")
    rows = generate_speech_set(cfg, engine, [cfg.wakeword], 3,
                               cfg.paths.positive_dir, "positive", rng)
    assert len(rows) == 3
    assert all(r.label == "positive" for r in rows)
    assert all(r.source == "silence" for r in rows)
    assert all(r.duration_ms > 0 for r in rows)
    for r in rows:
        assert (tmp_path / r.path).is_file()
        assert r.duration_ms <= cfg.audio.clip_duration_ms


def test_import_negatives_slices_sources(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    cfg.dataset.negative_target = 2
    neg_dir = Path(cfg.paths.negative_dir)
    neg_dir.mkdir(parents=True, exist_ok=True)
    sr = cfg.audio.sample_rate
    # 3.5 s of tone -> two non-overlapping 1.5 s clips (0.5 s remainder dropped)
    n = int(3.5 * sr)
    tone = (np.sin(2 * np.pi * 300 * np.arange(n) / sr) * 0.5).astype(np.float32)
    save_wav_pcm16(neg_dir / "source.wav", tone, sr)

    rng = np.random.default_rng(0)
    rows = import_negatives(cfg, rng)
    assert len(rows) == 2
    assert all(r.label == "negative" and r.source == "import" for r in rows)


def test_import_negatives_synthesises_when_empty(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    cfg.dataset.negative_target = 5
    Path(cfg.paths.negative_dir).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = import_negatives(cfg, rng)
    assert len(rows) == 5
    assert all(r.source == "synthetic_noise" for r in rows)


def test_assign_splits_are_stratified_and_deterministic(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    rows = [Row(f"p{i}.wav", "positive", "silence") for i in range(10)]
    rows += [Row(f"n{i}.wav", "negative", "import") for i in range(10)]
    assign_splits(rows, cfg.dataset.splits, np.random.default_rng(0))
    for label in ("positive", "negative"):
        labelled = [r for r in rows if r.label == label]
        counts = {s: sum(1 for r in labelled if r.split == s)
                  for s in ("train", "val", "test")}
        assert counts["train"] == 8  # 0.8 * 10
        assert counts["val"] == 1
        assert counts["test"] == 1


def test_manifest_write_and_reload(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    rows = [Row("dataset/positive/positive_000000.wav", "positive", "silence", "train", 700)]
    write_manifest(cfg, rows)
    reloaded = _load_existing_manifest(cfg)
    assert len(reloaded) == 1
    r = reloaded[0]
    assert r.path == "dataset/positive/positive_000000.wav"
    assert r.label == "positive" and r.split == "train" and r.duration_ms == 700


def test_label_to_target():
    assert label_to_target("positive") == 1
    assert label_to_target("hard_negative") == 0
    assert label_to_target("negative") == 0


def test_generate_dataset_only_preserves_other_groups(tmp_path: Path):
    cfg = make_cfg(tmp_path)
    # positives only
    generate_dataset(cfg, only=["positives"], force_tts="silence")
    rows = _load_existing_manifest(cfg)
    assert {r.label for r in rows} == {"positive"}
    # negatives only -> positives must be preserved
    generate_dataset(cfg, only=["negatives"], force_tts="silence")
    rows = _load_existing_manifest(cfg)
    labels = {r.label for r in rows}
    assert "positive" in labels and "negative" in labels
    assert sum(r.label == "positive" for r in rows) == 3
