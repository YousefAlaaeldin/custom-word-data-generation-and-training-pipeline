"""Dataset generation orchestration.

Produces three labelled groups and a manifest:
  * ``positive``      — synthesised "hey zen"
  * ``hard_negative`` — synthesised confusable phrases (hey ben/jen/sam ...)
  * ``negative``      — general audio imported from dataset/negative/ and sliced
                        into fixed-length clips

All clips are 16 kHz / mono / PCM-16. Paths in the manifest are stored relative
to the project root for portability.
"""

from __future__ import annotations

import csv
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from tqdm import tqdm

from common.logging_utils import get_logger
from common.paths import ensure_dir, iter_audio_files
from preprocessing.audio_io import (
    load_audio,
    ms_to_samples,
    peak_normalize,
    save_wav_pcm16,
    trim_silence,
)
from datagen.tts import TTSEngine, build_tts
from datagen.variation import apply_variation, sample_variation

log = get_logger("datagen")

MANIFEST_FIELDS = ["path", "label", "source", "split", "duration_ms", "text"]
LABELS = ("positive", "hard_negative", "negative")
_MIN_CLIP_MS = 100  # discard synthesised clips shorter than this


@dataclass
class Row:
    """One manifest entry."""

    path: str
    label: str
    source: str
    split: str = ""
    duration_ms: int = 0
    text: str = ""  # synthesised phrase (enables per-phrase evaluation)


def label_to_target(label: str) -> int:
    """Binary training target: positives are 1, everything else is 0."""
    return 1 if label == "positive" else 0


def _relpath(cfg: Any, path: str | Path) -> str:
    """Project-root-relative POSIX path (falls back to absolute if outside root)."""
    root = Path(cfg.paths._root).resolve()
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def _postprocess(
    raw_path: Path, sr: int, variation_cfg: Any, rng: np.random.Generator,
    max_ms: int, trim: bool,
) -> np.ndarray:
    """Load an engine's raw WAV and turn it into a normalised 16 kHz clip."""
    audio, _ = load_audio(raw_path, target_sr=sr, mono=True)
    audio = apply_variation(audio, sr, sample_variation(variation_cfg, rng))
    if trim:
        audio = trim_silence(audio, top_db=30.0)
    max_n = ms_to_samples(max_ms, sr)
    if audio.shape[0] > max_n:
        audio = audio[:max_n]
    return peak_normalize(audio, 0.95)


def generate_speech_set(
    cfg: Any, engine: TTSEngine, phrases: Sequence[str], target: int,
    out_dir: str | Path, label: str, rng: np.random.Generator,
) -> list[Row]:
    """Synthesise ``target`` clips drawn from ``phrases`` into ``out_dir``."""
    out_dir = ensure_dir(out_dir)
    sr = int(cfg.audio.sample_rate)
    variation_cfg = cfg.tts.variation
    trim = bool(variation_cfg.trim_silence)
    max_ms = int(cfg.audio.clip_duration_ms)
    min_n = ms_to_samples(_MIN_CLIP_MS, sr)

    rows: list[Row] = []
    made = 0
    file_idx = 0
    attempts = 0
    max_attempts = target * 3 + 10

    pbar = tqdm(total=target, desc=label, unit="clip")
    with tempfile.TemporaryDirectory() as tmpdir:
        raw = Path(tmpdir) / "raw.wav"
        while made < target and attempts < max_attempts:
            attempts += 1
            phrase = phrases[int(rng.integers(0, len(phrases)))]
            if not engine.synthesize(phrase, raw):
                continue
            try:
                audio = _postprocess(raw, sr, variation_cfg, rng, max_ms, trim)
            except Exception as exc:
                log.warning("post-processing failed (%s): %s", phrase, exc)
                continue
            if audio.size < min_n:
                continue
            fpath = out_dir / f"{label}_{file_idx:06d}.wav"
            file_idx += 1
            save_wav_pcm16(fpath, audio, sr)
            rows.append(
                Row(_relpath(cfg, fpath), label, engine.name,
                    duration_ms=int(round(1000 * audio.shape[0] / sr)), text=phrase)
            )
            made += 1
            pbar.update(1)
    pbar.close()

    if made < target:
        log.warning("%s: generated only %d/%d clips (engine=%s)",
                    label, made, target, engine.name)
    return rows


def import_negatives(cfg: Any, rng: np.random.Generator) -> list[Row]:
    """Slice general negatives from dataset/negative/ into fixed-length clips.

    Originals may be any length (podcasts, audiobooks, ambient). Clips are
    written to dataset/negative/clips/. If too few are available, the deficit is
    filled with synthetic noise only for smoke runs or when no sources exist
    (so real datasets are never silently padded).
    """
    sr = int(cfg.audio.sample_rate)
    neg_dir = Path(cfg.paths.negative_dir)
    clips_dir = ensure_dir(neg_dir / "clips")
    target = int(cfg.dataset.negative_target)
    clip_n = ms_to_samples(cfg.audio.clip_duration_ms, sr)

    sources = [
        p for p in iter_audio_files(neg_dir)
        if clips_dir not in p.parents and p.parent != clips_dir
    ]
    log.info("Found %d general-negative source file(s) in %s", len(sources), neg_dir)

    rows: list[Row] = []
    made = 0
    file_idx = 0
    pbar = tqdm(total=target, desc="negative", unit="clip")

    for src in sources:
        if made >= target:
            break
        try:
            audio, _ = load_audio(src, target_sr=sr, mono=True)
        except Exception as exc:
            log.warning("skip unreadable negative %s: %s", src, exc)
            continue
        pos = 0
        while pos + clip_n <= audio.shape[0] and made < target:
            seg = audio[pos : pos + clip_n]
            pos += clip_n  # non-overlapping
            if float(np.sqrt(np.mean(seg ** 2))) < 1e-4:
                continue  # skip near-silent segments
            fpath = clips_dir / f"negative_{file_idx:06d}.wav"
            file_idx += 1
            save_wav_pcm16(fpath, peak_normalize(seg, 0.95), sr)
            rows.append(Row(_relpath(cfg, fpath), "negative", "import",
                            duration_ms=int(cfg.audio.clip_duration_ms)))
            made += 1
            pbar.update(1)

    if made < target:
        deficit = target - made
        allow_synth = bool(cfg.get("_smoke", False)) or not sources
        if allow_synth:
            reason = "no source files" if not sources else "smoke run"
            log.warning("Negatives: %d/%d from imports; synthesising %d noise clips (%s). "
                        "Add real audio to %s for a good model.",
                        made, target, deficit, reason, neg_dir)
            for _ in range(deficit):
                seg = rng.standard_normal(clip_n).astype(np.float32) * 0.05
                fpath = clips_dir / f"negative_{file_idx:06d}.wav"
                file_idx += 1
                save_wav_pcm16(fpath, seg, sr)
                rows.append(Row(_relpath(cfg, fpath), "negative", "synthetic_noise",
                                duration_ms=int(cfg.audio.clip_duration_ms)))
                made += 1
                pbar.update(1)
        else:
            log.warning("Negatives: only %d/%d clips. Add more audio to %s.",
                        made, target, neg_dir)
    pbar.close()
    return rows


def import_recordings(cfg: Any, label: str, base_dir: str | Path, text: str = "") -> list[Row]:
    """Include real human recordings placed under ``<base_dir>/recorded/``.

    Referenced in place (assumed 16 kHz mono, e.g. written by record_samples.py)
    and tagged source="recording" so real-voice samples join the synthesised set.
    Real positives are the single biggest lever for live-mic accuracy.
    """
    sr = int(cfg.audio.sample_rate)
    rec_dir = Path(base_dir) / "recorded"
    rows: list[Row] = []
    for path in iter_audio_files(rec_dir):
        try:
            audio, _ = load_audio(path, target_sr=sr, mono=True)
        except Exception as exc:
            log.warning("skip unreadable recording %s: %s", path, exc)
            continue
        rows.append(Row(_relpath(cfg, path), label, "recording",
                        duration_ms=int(round(1000 * audio.shape[0] / sr)), text=text))
    if rows:
        log.info("%s: included %d real recording(s) from %s", label, len(rows), rec_dir)
    return rows


def assign_splits(rows: list[Row], splits: Any, rng: np.random.Generator) -> list[Row]:
    """Assign train/val/test per row, stratified within each label."""
    by_label: dict[str, list[Row]] = {}
    for row in rows:
        by_label.setdefault(row.label, []).append(row)

    for items in by_label.values():
        order = np.arange(len(items))
        rng.shuffle(order)
        n = len(items)
        n_train = int(n * float(splits.train))
        n_val = int(n * float(splits.val))
        for rank, idx in enumerate(order):
            if rank < n_train:
                items[idx].split = "train"
            elif rank < n_train + n_val:
                items[idx].split = "val"
            else:
                items[idx].split = "test"
    return rows


def _load_existing_manifest(cfg: Any) -> list[Row]:
    manifest = Path(cfg.paths.manifest)
    if not manifest.is_file():
        return []
    rows: list[Row] = []
    with manifest.open("r", newline="", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            rows.append(Row(rec["path"], rec["label"], rec.get("source", ""),
                            rec.get("split", ""), int(rec.get("duration_ms") or 0),
                            rec.get("text", "")))
    return rows


def write_manifest(cfg: Any, rows: list[Row]) -> Path:
    manifest = Path(cfg.paths.manifest)
    ensure_dir(manifest.parent)
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "path": row.path, "label": row.label, "source": row.source,
                "split": row.split, "duration_ms": row.duration_ms, "text": row.text,
            })
    return manifest


def _log_summary(cfg: Any, rows: list[Row], manifest: Path) -> None:
    from collections import Counter

    by_label = Counter(r.label for r in rows)
    by_split = Counter(r.split for r in rows)
    log.info("Manifest written: %s (%d clips total)", manifest, len(rows))
    for label in LABELS:
        log.info("  %-14s %d", label, by_label.get(label, 0))
    log.info("  splits: train=%d val=%d test=%d",
             by_split.get("train", 0), by_split.get("val", 0), by_split.get("test", 0))


def generate_dataset(
    cfg: Any,
    only: Optional[Sequence[str]] = None,
    force_tts: Optional[str] = None,
) -> list[Row]:
    """Run dataset generation end to end (or a subset via ``only``).

    ``only`` is any subset of {"positives", "hard_negatives", "negatives"};
    untouched groups are preserved from the existing manifest so regenerating one
    group does not wipe the others.
    """
    rng = np.random.default_rng(int(cfg.get("seed", 1337)))
    steps = list(only) if only else ["positives", "hard_negatives", "negatives"]

    need_tts = "positives" in steps or "hard_negatives" in steps
    engine = build_tts(cfg, rng=rng, force=force_tts) if need_tts else None

    new_rows: list[Row] = []
    regenerated_labels: set[str] = set()

    if "positives" in steps:
        regenerated_labels.add("positive")
        new_rows += generate_speech_set(
            cfg, engine, [cfg.wakeword], int(cfg.dataset.positive_target),
            cfg.paths.positive_dir, "positive", rng)
        new_rows += import_recordings(cfg, "positive", cfg.paths.positive_dir, cfg.wakeword)
    if "hard_negatives" in steps:
        regenerated_labels.add("hard_negative")
        new_rows += generate_speech_set(
            cfg, engine, list(cfg.dataset.hard_negative_phrases),
            int(cfg.dataset.hard_negative_target),
            cfg.paths.hard_negative_dir, "hard_negative", rng)
        new_rows += import_recordings(cfg, "hard_negative", cfg.paths.hard_negative_dir)
    if "negatives" in steps:
        regenerated_labels.add("negative")
        new_rows += import_negatives(cfg, rng)

    # Preserve groups that were not regenerated this run.
    preserved = [r for r in _load_existing_manifest(cfg)
                 if r.label not in regenerated_labels]
    rows = preserved + new_rows

    assign_splits(rows, cfg.dataset.splits, rng)
    manifest = write_manifest(cfg, rows)
    _log_summary(cfg, rows, manifest)
    return rows


def rebuild_manifest(cfg: Any) -> list[Row]:
    """Rebuild manifest.csv by scanning the clips already on disk (including
    each group's recorded/ subfolder), without synthesising anything. The fast
    way to fold in new on-device recordings: seconds instead of re-running Piper.
    """
    import soundfile as sf

    rng = np.random.default_rng(int(cfg.get("seed", 1337)))

    def _dur_ms(path: Path) -> int:
        try:
            info = sf.info(str(path))
            return int(round(1000.0 * info.frames / info.samplerate))
        except Exception:
            return int(cfg.audio.clip_duration_ms)

    rows: list[Row] = []
    groups = [
        ("positive", cfg.paths.positive_dir, cfg.wakeword),
        ("hard_negative", cfg.paths.hard_negative_dir, ""),
    ]
    for label, directory, text in groups:
        n = 0
        for p in iter_audio_files(directory):
            source = "recording" if "recorded" in p.parts else "tts"
            rows.append(Row(_relpath(cfg, p), label, source, duration_ms=_dur_ms(p), text=text))
            n += 1
        log.info("%s: %d clip(s)", label, n)

    neg_clips = Path(cfg.paths.negative_dir) / "clips"
    n = 0
    for p in iter_audio_files(neg_clips):
        rows.append(Row(_relpath(cfg, p), "negative", "import", duration_ms=_dur_ms(p)))
        n += 1
    log.info("negative: %d clip(s)", n)

    assign_splits(rows, cfg.dataset.splits, rng)
    manifest = write_manifest(cfg, rows)
    _log_summary(cfg, rows, manifest)
    return rows
