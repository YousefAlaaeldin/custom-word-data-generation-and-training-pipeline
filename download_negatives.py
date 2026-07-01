#!/usr/bin/env python
"""CLI: download a starter set of general negatives + augmentation noise.

    LibriSpeech dev-clean  -> dataset/negative/librispeech/   (speech negatives, ~337 MB)
    ESC-50                 -> dataset/noise/esc50/            (environmental noise, ~600 MB)

These are only *starter* sets so you can train a real model without hunting for
audio. For best false-accept robustness, also add domain audio (your TV, your
room, music you play, etc.) to dataset/negative/. Re-running is cheap — the
downloaded archives are cached under dataset/_downloads/.

Examples
--------
    python download_negatives.py                    # both sets
    python download_negatives.py --what negatives    # LibriSpeech only
    python download_negatives.py --what noise        # ESC-50 only
    python download_negatives.py --librispeech-subset test-clean
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path

from common import ensure_dir, get_logger, load_config, setup_logging

log = get_logger("download")

LIBRISPEECH = {
    "dev-clean": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "test-clean": "https://www.openslr.org/resources/12/test-clean.tar.gz",
}
ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip"


def _download(url: str, dest: Path) -> Path:
    """Stream ``url`` to ``dest`` (skips if already present)."""
    if dest.exists() and dest.stat().st_size > 0:
        log.info("cached: %s", dest.name)
        return dest
    ensure_dir(dest.parent)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        import requests
        from tqdm import tqdm

        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            with open(tmp, "wb") as fh, tqdm(
                total=total, unit="B", unit_scale=True, desc=dest.name
            ) as bar:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
                    bar.update(len(chunk))
    except Exception:  # pragma: no cover - network fallback
        import urllib.request

        log.info("requests failed; falling back to urllib for %s", url)
        urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(dest, filter="data")  # Python 3.12+ safe filter
        except TypeError:
            tar.extractall(dest)


def download_librispeech(cfg, subset: str, cache: Path) -> Path:
    archive = _download(LIBRISPEECH[subset], cache / f"librispeech-{subset}.tar.gz")
    dest = ensure_dir(Path(cfg.paths.negative_dir) / "librispeech")
    log.info("extracting %s -> %s", archive.name, dest)
    _safe_extract_tar(archive, dest)
    n = sum(1 for _ in dest.rglob("*.flac"))
    log.info("LibriSpeech %s: %d flac files under %s", subset, n, dest)
    return dest


def download_esc50(cfg, cache: Path) -> Path:
    archive = _download(ESC50_URL, cache / "esc50-master.zip")
    dest = ensure_dir(Path(cfg.paths.noise_dir) / "esc50")
    log.info("extracting %s -> %s", archive.name, dest)
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmpdir)
        audio_dirs = [p for p in Path(tmpdir).rglob("audio") if p.is_dir()]
        if not audio_dirs:
            raise RuntimeError("ESC-50 archive did not contain an 'audio/' folder")
        moved = 0
        for wav in audio_dirs[0].glob("*.wav"):
            shutil.copy2(wav, dest / wav.name)
            moved += 1
    log.info("ESC-50: %d wav files under %s", moved, dest)
    return dest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--what", nargs="+", choices=["negatives", "noise", "all"],
                        default=["all"])
    parser.add_argument("--librispeech-subset", choices=list(LIBRISPEECH),
                        default="dev-clean")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg.logging.level)
    cache = ensure_dir(Path(cfg.paths.dataset_dir) / "_downloads")

    what = set(args.what)
    if "all" in what:
        what = {"negatives", "noise"}
    if "negatives" in what:
        download_librispeech(cfg, args.librispeech_subset, cache)
    if "noise" in what:
        download_esc50(cfg, cache)

    log.info("Done. Next: python generate_dataset.py")


if __name__ == "__main__":
    main()
