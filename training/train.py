"""Training loop: compile, fit with callbacks, and write metrics/artifacts.

Outputs (under ``output/``):
  * ``model.keras``                  — trained Keras model (best weights restored)
  * ``checkpoints/best.keras``       — best-by-val-AUC checkpoint
  * ``checkpoints/last.keras``       — most recent epoch (resume)
  * ``checkpoints/epoch_NNN.keras``  — periodic snapshots
  * ``plots/training_curves.png``    — live loss/metric curves
  * ``logs/training_log.csv`` + ``logs/tensorboard/`` — CSV + TensorBoard
  * ``training_metrics.json``        — history + final val/test metric suite
  * ``feature_spec.json``            — feature geometry (for export / mic test)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras

from common import ensure_dir, get_logger, read_manifest, rows_for_split
from evaluation.metrics import binary_metrics
from models import build_model, model_stats
from preprocessing.features import feature_spec
from training.callbacks import EpochState, LivePlotCallback, PeriodicCheckpoint
from training.dataset import compute_class_weight, make_dataset, split_labels

log = get_logger("train")


def _collect_predictions(model, ds) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a dataset, returning ``(y_true, y_prob)`` in order."""
    y_true, y_prob = [], []
    for x_batch, y_batch in ds:
        y_prob.append(model(x_batch, training=False).numpy().reshape(-1))
        y_true.append(y_batch.numpy().reshape(-1))
    if not y_true:
        return np.array([]), np.array([])
    return np.concatenate(y_true), np.concatenate(y_prob)


def _build_callbacks(cfg: Any, output_dir: Path, monitor: str, has_val: bool, resume: bool):
    ckpt_dir = ensure_dir(output_dir / "checkpoints")
    logs_dir = ensure_dir(output_dir / "logs")
    plots_dir = output_dir / "plots"
    tr = cfg.training
    mode = cfg.training.early_stopping.mode if has_val else "min"

    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.ModelCheckpoint(str(ckpt_dir / "last.keras"), save_best_only=False),
        PeriodicCheckpoint(ckpt_dir, tr.checkpoint.period_epochs),
        keras.callbacks.CSVLogger(str(logs_dir / "training_log.csv"), append=resume),
        keras.callbacks.TensorBoard(log_dir=str(logs_dir / "tensorboard")),
        LivePlotCallback(plots_dir),
        EpochState(ckpt_dir / "state.json"),
    ]
    if has_val:
        callbacks.append(keras.callbacks.ModelCheckpoint(
            str(ckpt_dir / "best.keras"), monitor=monitor,
            mode=tr.checkpoint.mode, save_best_only=True))
        if bool(tr.early_stopping.enabled):
            callbacks.append(keras.callbacks.EarlyStopping(
                monitor=monitor, mode=tr.early_stopping.mode,
                patience=int(tr.early_stopping.patience), restore_best_weights=True))
        if bool(tr.lr_schedule.enabled):
            callbacks.append(keras.callbacks.ReduceLROnPlateau(
                monitor=monitor, mode=tr.checkpoint.mode,
                factor=float(tr.lr_schedule.factor),
                patience=int(tr.lr_schedule.patience),
                min_lr=float(tr.lr_schedule.min_lr)))
    return callbacks


def train(cfg: Any, resume: bool = False) -> dict[str, Any]:
    tf.random.set_seed(int(cfg.get("seed", 1337)))
    output_dir = ensure_dir(cfg.paths.output_dir)

    rows = read_manifest(cfg)
    train_rows = rows_for_split(rows, "train")
    val_rows = rows_for_split(rows, "val")
    test_rows = rows_for_split(rows, "test")
    if not train_rows:
        raise SystemExit("No 'train' rows in the manifest. Run generate_dataset.py first.")

    batch_size = int(cfg.training.batch_size)

    # Per-sample loss weights: fold the balanced class weight together with an
    # extra multiplier for on-device "recording" clips (training.recording_weight).
    # Keras won't accept class_weight + dataset sample-weights together, so we bake
    # both into one weight here and pass it through the dataset.
    class_weight = None
    if str(cfg.training.class_weight) == "balanced":
        class_weight = compute_class_weight(split_labels(train_rows))
        log.info("class weights: %s", class_weight)
    recording_weight = float(cfg.training.get("recording_weight", 1.0))
    n_recording = sum(1 for r in train_rows if r.get("source") == "recording")

    sample_weights = None
    if class_weight is not None or recording_weight != 1.0:
        cw = class_weight or {0: 1.0, 1: 1.0}
        train_labels = split_labels(train_rows)
        sample_weights = [
            float(cw[int(lbl)]) * (recording_weight if r.get("source") == "recording" else 1.0)
            for r, lbl in zip(train_rows, train_labels)
        ]
        log.info("recording_weight=%.1f applied to %d/%d train clips (source=recording)",
                 recording_weight, n_recording, len(train_rows))

    train_ds, input_shape = make_dataset(
        cfg, train_rows, augment=bool(cfg.augmentation.enabled), shuffle=True,
        batch_size=batch_size, sample_weights=sample_weights)
    val_ds = None
    if val_rows:
        val_ds, _ = make_dataset(cfg, val_rows, augment=False, shuffle=False, batch_size=batch_size)

    monitor = "val_auc" if val_ds is not None else "auc"

    # Build or resume the model.
    initial_epoch = 0
    last_ckpt = Path(cfg.paths.output_dir) / "checkpoints" / "last.keras"
    if resume and last_ckpt.is_file():
        log.info("Resuming from %s", last_ckpt)
        model = keras.models.load_model(last_ckpt)
        state = Path(cfg.paths.output_dir) / "checkpoints" / "state.json"
        if state.is_file():
            initial_epoch = int(json.loads(state.read_text()).get("completed_epoch", 0))
    else:
        model = build_model(cfg, input_shape=input_shape)
        model.compile(
            optimizer=keras.optimizers.Adam(float(cfg.training.learning_rate)),
            loss=keras.losses.BinaryCrossentropy(),
            metrics=[
                keras.metrics.BinaryAccuracy(name="accuracy"),
                keras.metrics.Precision(name="precision"),
                keras.metrics.Recall(name="recall"),
                keras.metrics.AUC(name="auc"),
            ],
        )

    stats = model_stats(model)
    log.info("Model '%s': %d params (~%.1f KB int8), input %s",
             stats["name"], stats["params"], stats["est_int8_kb"], input_shape)
    model.summary(print_fn=lambda line: log.info(line))

    callbacks = _build_callbacks(cfg, output_dir, monitor, val_ds is not None, resume)

    log.info("Training '%s' for %d epochs (batch %d)...",
             cfg.model.architecture, int(cfg.training.epochs), batch_size)
    history = model.fit(
        train_ds,                       # sample weights ride inside the dataset
        validation_data=val_ds,
        epochs=int(cfg.training.epochs),
        initial_epoch=initial_epoch,
        callbacks=callbacks,
        verbose=1,
    )

    # Persist the (best-weights-restored) model and the feature spec.
    model_path = output_dir / "model.keras"
    model.save(model_path)
    spec = feature_spec(cfg)
    (output_dir / "feature_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # Final metric suite at the default 0.5 threshold.
    final: dict[str, Any] = {}
    if val_ds is not None:
        final["val"] = binary_metrics(*_collect_predictions(model, val_ds), threshold=0.5)
    if test_rows:
        test_ds, _ = make_dataset(cfg, test_rows, augment=False, shuffle=False, batch_size=batch_size)
        final["test"] = binary_metrics(*_collect_predictions(model, test_ds), threshold=0.5)

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best_epoch = None
    if "val_auc" in hist and hist["val_auc"]:
        best_epoch = int(np.argmax(hist["val_auc"])) + 1

    metrics_json = {
        "architecture": cfg.model.architecture,
        "smoke": bool(cfg.get("_smoke", False)),
        "epochs_run": len(hist.get("loss", [])),
        "best_epoch": best_epoch,
        "default_threshold": 0.5,
        "params": stats["params"],
        "estimated_int8_kb": stats["est_int8_kb"],
        "feature_spec": spec,
        "class_weight": class_weight,
        "recording_weight": recording_weight,
        "n_recording_train": int(n_recording),
        "history": hist,
        "final": final,
    }
    metrics_path = output_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")

    log.info("Saved model -> %s", model_path)
    log.info("Saved metrics -> %s", metrics_path)
    if "val" in final:
        v = final["val"]
        log.info("Final VAL @0.5: acc=%.3f precision=%.3f recall=%.3f f1=%.3f auc=%.3f",
                 v["accuracy"], v["precision"], v["recall"], v["f1"], v["auc"])
    return metrics_json
