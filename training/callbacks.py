"""Custom Keras callbacks for training observability.

* :class:`LivePlotCallback`   — redraws loss/metric curves to a PNG every epoch
* :class:`PeriodicCheckpoint`  — saves the model every N epochs (for long runs)
* :class:`EpochState`          — records the last completed epoch (for --resume)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402
from tensorflow import keras  # noqa: E402

from common.logging_utils import get_logger  # noqa: E402

log = get_logger("train")

__all__ = ["LivePlotCallback", "PeriodicCheckpoint", "EpochState"]


class LivePlotCallback(keras.callbacks.Callback):
    """Save up-to-date loss and validation-metric curves after each epoch."""

    def __init__(self, plot_dir: str | Path) -> None:
        super().__init__()
        self.dir = Path(plot_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.history: dict[str, list[float]] = {}

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        logs = logs or {}
        for key, value in logs.items():
            self.history.setdefault(key, []).append(float(value))
        self._render()

    def _render(self) -> None:
        try:
            fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(11, 4))
            epochs = range(1, len(self.history.get("loss", [])) + 1)

            if "loss" in self.history:
                ax_loss.plot(epochs, self.history["loss"], label="train")
            if "val_loss" in self.history:
                ax_loss.plot(epochs, self.history["val_loss"], label="val")
            ax_loss.set_title("Loss")
            ax_loss.set_xlabel("epoch")
            ax_loss.legend()
            ax_loss.grid(alpha=0.3)

            for key in ("val_auc", "val_precision", "val_recall", "val_accuracy"):
                if key in self.history:
                    ax_metric.plot(epochs, self.history[key], label=key.replace("val_", ""))
            ax_metric.set_title("Validation metrics")
            ax_metric.set_xlabel("epoch")
            ax_metric.set_ylim(0.0, 1.02)
            ax_metric.legend()
            ax_metric.grid(alpha=0.3)

            fig.tight_layout()
            fig.savefig(self.dir / "training_curves.png", dpi=110)
            plt.close(fig)
        except Exception as exc:  # pragma: no cover - plotting must never break training
            log.debug("live plot skipped: %s", exc)


class PeriodicCheckpoint(keras.callbacks.Callback):
    """Save ``epoch_NNN.keras`` every ``period`` epochs (in addition to best/last)."""

    def __init__(self, ckpt_dir: str | Path, period: int) -> None:
        super().__init__()
        self.dir = Path(ckpt_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.period = max(1, int(period))

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        completed = epoch + 1
        if completed % self.period == 0:
            path = self.dir / f"epoch_{completed:03d}.keras"
            self.model.save(path)
            log.info("periodic checkpoint -> %s", path.name)


class EpochState(keras.callbacks.Callback):
    """Persist the last completed epoch so training can resume."""

    def __init__(self, path: str | Path) -> None:
        super().__init__()
        self.path = Path(path)

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"completed_epoch": int(epoch + 1)}), encoding="utf-8")
