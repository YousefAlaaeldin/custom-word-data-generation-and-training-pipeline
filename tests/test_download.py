"""Tests for download_negatives.py — extraction/placement logic (no network)."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np

import download_negatives as dn
from common import ensure_dir, load_config
from preprocessing.audio_io import save_wav_pcm16


def _wav_bytes(tmp_path: Path) -> bytes:
    p = tmp_path / "a.wav"
    save_wav_pcm16(p, np.zeros(1600, np.float32), 16000)
    return p.read_bytes()


def _cfg(tmp_path: Path):
    cfg = load_config()
    cfg.paths._root = str(tmp_path)
    cfg.paths.dataset_dir = str(tmp_path / "dataset")
    cfg.paths.negative_dir = str(tmp_path / "dataset" / "negative")
    cfg.paths.noise_dir = str(tmp_path / "dataset" / "noise")
    return cfg


def _patch_download(monkeypatch, archive_src: Path):
    import shutil

    def fake(url, dest):
        ensure_dir(dest.parent)
        shutil.copy2(archive_src, dest)
        return dest

    monkeypatch.setattr(dn, "_download", fake)


def test_esc50_extract_moves_wavs(tmp_path, monkeypatch):
    wb = _wav_bytes(tmp_path)
    archive = tmp_path / "esc.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("ESC-50-master/audio/1-100.wav", wb)
        zf.writestr("ESC-50-master/audio/2-200.wav", wb)
        zf.writestr("ESC-50-master/meta/esc50.csv", "filename,category\n")
    _patch_download(monkeypatch, archive)

    cfg = _cfg(tmp_path)
    dn.download_esc50(cfg, ensure_dir(tmp_path / "cache"))

    dest = Path(cfg.paths.noise_dir) / "esc50"
    assert (dest / "1-100.wav").is_file()
    assert (dest / "2-200.wav").is_file()
    assert not (dest / "esc50.csv").exists()  # only audio is moved


def test_librispeech_extract_keeps_flac(tmp_path, monkeypatch):
    archive = tmp_path / "libri.tar.gz"
    flac = b"FLACdummy"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("LibriSpeech/dev-clean/1/2/1-2-0000.flac")
        info.size = len(flac)
        tar.addfile(info, io.BytesIO(flac))
    _patch_download(monkeypatch, archive)

    cfg = _cfg(tmp_path)
    dest = dn.download_librispeech(cfg, "dev-clean", ensure_dir(tmp_path / "cache"))

    flacs = list(Path(dest).rglob("*.flac"))
    assert len(flacs) == 1
