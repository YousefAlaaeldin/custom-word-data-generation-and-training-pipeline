"""Evaluate a trained model and write ``output/evaluation_report.md``.

Scores the chosen split, broken down by category (positive / hard_negative /
general negative), by **confusable phrase** (so you can see which "hey ___"
trips it up), and by source. Sweeps thresholds to recommend an operating point,
and renders a confusion matrix + threshold-sweep figure.

TensorFlow is imported lazily so the pure-Python helpers stay test-friendly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from common import ensure_dir, get_logger, resolve_clip_path
from evaluation.metrics import binary_metrics, confusion_counts, sweep_thresholds
from preprocessing.audio_io import load_audio
from preprocessing.features import FeatureExtractor

log = get_logger("evaluate")

__all__ = ["load_trained_model", "score_rows", "recommend_threshold",
           "render_report", "evaluate"]


def load_trained_model(model_path: str | Path):
    from tensorflow import keras

    return keras.models.load_model(str(model_path))


def score_rows(cfg: Any, model, rows: list[dict[str, str]], batch_size: int = 64):
    """Return ``(y_true, y_prob, meta)`` for the given manifest rows."""
    from common import target_for_label

    extractor = FeatureExtractor(cfg)
    sr = int(cfg.audio.sample_rate)
    feats = np.empty((len(rows), *extractor.output_shape), dtype=np.float32)
    y_true = np.empty(len(rows), dtype=np.int64)
    meta: list[dict[str, str]] = []

    kept = 0
    for row in rows:
        path = resolve_clip_path(cfg, row["path"])
        try:
            audio, _ = load_audio(path, target_sr=sr, mono=True)
        except Exception as exc:
            log.warning("skip unreadable clip %s: %s", path, exc)
            continue
        feats[kept] = extractor(audio)
        y_true[kept] = target_for_label(row["label"])
        meta.append({"label": row["label"], "text": row.get("text", ""),
                     "source": row.get("source", "")})
        kept += 1

    feats = feats[:kept]
    y_true = y_true[:kept]
    y_prob = model.predict(feats, batch_size=batch_size, verbose=0).reshape(-1)
    return y_true, y_prob, meta


def estimate_fp_per_hour(fpr: float, hop_ms: float) -> float:
    windows_per_hour = 3_600_000.0 / float(hop_ms)
    return float(fpr) * windows_per_hour


def recommend_threshold(y_true, y_prob, cfg: Any) -> dict[str, Any]:
    """Sweep thresholds and recommend an operating point.

    Preference: the lowest-threshold / highest-recall point whose estimated
    false-accepts per hour meet ``evaluation.target_fp_per_hour``; if none do,
    fall back to the best-F1 threshold.
    """
    start, stop, step = cfg.evaluation.threshold_sweep
    sweep = sweep_thresholds(y_true, y_prob, start, stop, step)
    hop_ms = float(cfg.mic_test.hop_ms)
    for m in sweep:
        m["fp_per_hour"] = estimate_fp_per_hour(m["fpr"], hop_ms)

    best_f1 = max(sweep, key=lambda m: (m["f1"], m["recall"]))
    target = float(cfg.evaluation.target_fp_per_hour)
    meeting = [m for m in sweep if m["fp_per_hour"] <= target]
    by_target = max(meeting, key=lambda m: m["recall"]) if meeting else None
    recommended = by_target or best_f1
    return {
        "sweep": sweep,
        "best_f1": best_f1,
        "by_fp_target": by_target,
        "recommended": recommended,
        "target_fp_per_hour": target,
        "hop_ms": hop_ms,
    }


# --------------------------------------------------------------------------- #
# Grouped breakdowns
# --------------------------------------------------------------------------- #
def _group_stats(y_prob_sub: np.ndarray, threshold: float) -> tuple[int, float, float]:
    n = int(y_prob_sub.shape[0])
    if n == 0:
        return 0, 0.0, 0.0
    pred_pos_rate = float(np.mean(y_prob_sub >= threshold))
    return n, pred_pos_rate, float(np.mean(y_prob_sub))


def _by_key(meta: list[dict[str, str]], key: str) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, m in enumerate(meta):
        groups.setdefault(m.get(key, ""), []).append(i)
    return groups


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #
def _fmt(x: float, p: int = 3) -> str:
    return "nan" if (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}f}"


def _metrics_row(label: str, m: dict[str, Any]) -> str:
    return (f"| {label} | {_fmt(m['accuracy'])} | {_fmt(m['precision'])} | "
            f"{_fmt(m['recall'])} | {_fmt(m['f1'])} | {_fmt(m['fpr'])} | "
            f"{_fmt(m['fnr'])} | {_fmt(m['auc'])} |")


def render_report(cfg: Any, model_path: Path, split: str,
                  y_true, y_prob, meta, rec: dict[str, Any]) -> str:
    thr = float(rec["recommended"]["threshold"])
    overall_thr = binary_metrics(y_true, y_prob, thr)
    overall_half = binary_metrics(y_true, y_prob, 0.5)
    tp, tn, fp, fn = confusion_counts(y_true, (np.asarray(y_prob) >= thr).astype(int))

    lines: list[str] = []
    lines.append(f"# Evaluation report: {cfg.wakeword!r}")
    lines.append("")
    lines.append(f"- Model: `{model_path}`  ({cfg.model.architecture})")
    lines.append(f"- Split: **{split}**, {len(y_true)} clips "
                 f"({int(np.sum(y_true))} positive / {int(len(y_true) - np.sum(y_true))} negative)")
    lines.append(f"- Feature backend: {cfg.features.backend}, shape "
                 f"{FeatureExtractor(cfg).output_shape}")
    lines.append("")

    lines.append("## Recommended threshold")
    why = ("meets the target false-accept budget"
           if rec["by_fp_target"] is not None else
           "maximises F1 (target FP/hour not achievable on this set)")
    lines.append(f"**{thr:.2f}** - {why}.")
    lines.append("")
    lines.append(f"- Target: <= {rec['target_fp_per_hour']:.2f} false-accepts/hour "
                 f"(assuming inference every {rec['hop_ms']:.0f} ms).")
    lines.append(f"- At {thr:.2f}: recall **{_fmt(overall_thr['recall'])}**, "
                 f"FPR {_fmt(overall_thr['fpr'])}, "
                 f"~ **{rec['recommended']['fp_per_hour']:.1f} FP/hour**.")
    lines.append("")

    lines.append("## Overall metrics")
    lines.append("| threshold | accuracy | precision | recall | f1 | fpr | fnr | auc |")
    lines.append("|---|---|---|---|---|---|---|---|")
    lines.append(_metrics_row(f"{thr:.2f} (rec.)", overall_thr))
    lines.append(_metrics_row("0.50", overall_half))
    lines.append("")

    lines.append(f"## Confusion matrix @ {thr:.2f}")
    lines.append("| | pred negative | pred positive |")
    lines.append("|---|---|---|")
    lines.append(f"| **actual negative** | {tn} (TN) | {fp} (FP) |")
    lines.append(f"| **actual positive** | {fn} (FN) | {tp} (TP) |")
    lines.append("")

    # By category
    lines.append("## By category")
    lines.append("| category | clips | mean prob | predicted-positive rate |")
    lines.append("|---|---|---|---|")
    for cat in ("positive", "hard_negative", "negative"):
        idx = [i for i, m in enumerate(meta) if m["label"] == cat]
        n, rate, mean_p = _group_stats(np.asarray(y_prob)[idx], thr)
        note = "detection" if cat == "positive" else "false-accept"
        lines.append(f"| {cat} | {n} | {_fmt(mean_p)} | {_fmt(rate)} ({note}) |")
    lines.append("")

    # By confusable phrase (hard negatives with text)
    phrase_idx = {i for i, m in enumerate(meta)
                  if m["label"] == "hard_negative" and m["text"]}
    if phrase_idx:
        lines.append("## Hard negatives by phrase (false-accept rate, worst first)")
        lines.append("| phrase | clips | mean prob | false-accept rate |")
        lines.append("|---|---|---|---|")
        rows_stats = []
        for phrase in {meta[i]["text"] for i in phrase_idx}:
            idx = [i for i in phrase_idx if meta[i]["text"] == phrase]
            n, rate, mean_p = _group_stats(np.asarray(y_prob)[idx], thr)
            rows_stats.append((phrase, n, mean_p, rate))
        for phrase, n, mean_p, rate in sorted(rows_stats, key=lambda r: -r[3]):
            lines.append(f"| {phrase!r} | {n} | {_fmt(mean_p)} | {_fmt(rate)} |")
        lines.append("")

    # By source
    lines.append("## By source")
    lines.append("| source | clips | mean prob | predicted-positive rate |")
    lines.append("|---|---|---|---|")
    for source, idx in sorted(_by_key(meta, "source").items()):
        n, rate, mean_p = _group_stats(np.asarray(y_prob)[idx], thr)
        lines.append(f"| {source or '(none)'} | {n} | {_fmt(mean_p)} | {_fmt(rate)} |")
    lines.append("")

    # Threshold sweep
    lines.append("## Threshold sweep")
    lines.append("| threshold | precision | recall | f1 | fpr | est. FP/hour |")
    lines.append("|---|---|---|---|---|---|")
    for m in rec["sweep"]:
        marker = " <- rec." if abs(m["threshold"] - thr) < 1e-9 else ""
        lines.append(f"| {m['threshold']:.2f}{marker} | {_fmt(m['precision'])} | "
                     f"{_fmt(m['recall'])} | {_fmt(m['f1'])} | {_fmt(m['fpr'])} | "
                     f"{m['fp_per_hour']:.1f} |")
    lines.append("")
    lines.append("Figures: `plots/confusion_matrix.png`, `plots/threshold_sweep.png`")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _plot_confusion(tn, fp, fn, tp, threshold, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mat = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1], ["pred neg", "pred pos"])
    ax.set_yticks([0, 1], ["actual neg", "actual pos"])
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > mat.max() / 2 else "black", fontsize=14)
    ax.set_title(f"Confusion @ {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_sweep(sweep, threshold, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = [m["threshold"] for m in sweep]
    fig, ax = plt.subplots(figsize=(7, 4))
    for key in ("precision", "recall", "f1", "fpr"):
        ax.plot(ts, [m[key] for m in sweep], label=key, marker=".")
    ax.axvline(threshold, color="grey", ls="--", label=f"rec. {threshold:.2f}")
    ax.set_xlabel("threshold")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title("Metrics vs. threshold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def evaluate(cfg: Any, split: str = "test", model_path: str | Path | None = None,
             threshold: float | None = None) -> dict[str, Any]:
    from common import read_manifest, rows_for_split

    output_dir = ensure_dir(cfg.paths.output_dir)
    model_path = Path(model_path) if model_path else output_dir / "model.keras"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}. Train first.")

    rows = read_manifest(cfg)
    rows = rows if split == "all" else rows_for_split(rows, split)
    if not rows:
        raise SystemExit(f"No rows for split '{split}'.")

    log.info("Evaluating %d clips (split=%s) with %s", len(rows), split, model_path.name)
    model = load_trained_model(model_path)
    y_true, y_prob, meta = score_rows(cfg, model, rows)

    rec = recommend_threshold(y_true, y_prob, cfg)
    if threshold is not None:
        # Honour an explicit override but keep the sweep for context.
        forced = binary_metrics(y_true, y_prob, threshold)
        forced["fp_per_hour"] = estimate_fp_per_hour(forced["fpr"], cfg.mic_test.hop_ms)
        rec["recommended"] = forced

    report = render_report(cfg, model_path, split, y_true, y_prob, meta, rec)
    report_path = output_dir / "evaluation_report.md"
    report_path.write_text(report, encoding="utf-8")

    thr = float(rec["recommended"]["threshold"])
    plots_dir = ensure_dir(output_dir / "plots")
    tp, tn, fp, fn = confusion_counts(y_true, (y_prob >= thr).astype(int))
    _plot_confusion(tn, fp, fn, tp, thr, plots_dir / "confusion_matrix.png")
    _plot_sweep(rec["sweep"], thr, plots_dir / "threshold_sweep.png")

    log.info("Recommended threshold %.2f (recall %.3f, ~%.1f FP/hour)",
             thr, rec["recommended"]["recall"], rec["recommended"]["fp_per_hour"])
    log.info("Report -> %s", report_path)
    return {"recommended_threshold": thr, "report": str(report_path),
            "recommendation": rec["recommended"]}
