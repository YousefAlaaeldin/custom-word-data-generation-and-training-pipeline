"""Configuration loading and validation for the Hey-Zen wake-word pipeline.

``config/hey_zen.yaml`` is the single source of truth. :func:`load_config` reads
it, optionally applies the ``smoke:`` overrides for a fast end-to-end run,
resolves all relative paths to absolute locations against the project root, and
validates a handful of invariants before returning an attribute-accessible dict.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

__all__ = ["AttrDict", "load_config", "DEFAULT_CONFIG_PATH"]

# config/ lives directly under the project root, so the root is two levels up
# from this file (common/config.py -> common/ -> <root>).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "hey_zen.yaml"

ALLOWED_FEATURE_BACKENDS = {"librosa", "micro_frontend", "mfcc"}
ALLOWED_ARCHITECTURES = {"ds_cnn", "tiny_cnn", "mobilenet_tiny"}
ALLOWED_TTS_ENGINES = {"piper", "pyttsx3"}

_RESOLVABLE_PATH_KEYS = (
    "dataset_dir",
    "positive_dir",
    "hard_negative_dir",
    "negative_dir",
    "noise_dir",
    "output_dir",
    "manifest",
)


class AttrDict(dict):
    """A ``dict`` whose keys are also reachable as attributes, recursively.

    ``cfg.audio.sample_rate`` and ``cfg["audio"]["sample_rate"]`` are equivalent.
    Nested dicts/lists are wrapped on construction so the whole config tree
    supports dotted access.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for key, value in list(self.items()):
            super().__setitem__(key, self._wrap(value))

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        if isinstance(value, AttrDict):
            return value
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(v) for v in value]
        return value

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - thin shim
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = self._wrap(value)

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, self._wrap(value))

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError as exc:  # pragma: no cover - thin shim
            raise AttributeError(name) from exc


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _apply_smoke(raw: dict) -> dict:
    """Fold the ``smoke:`` overrides into the matching top-level keys."""
    smoke = raw.get("smoke") or {}
    merged = copy.deepcopy(raw)
    dataset = merged.setdefault("dataset", {})
    for key in ("positive_target", "hard_negative_target", "negative_target"):
        if key in smoke:
            dataset[key] = smoke[key]
    training = merged.setdefault("training", {})
    for src, dst in (("epochs", "epochs"), ("batch_size", "batch_size")):
        if src in smoke:
            training[dst] = smoke[src]
    if "representative_samples" in smoke:
        merged.setdefault("export", {})["representative_samples"] = smoke[
            "representative_samples"
        ]
    return merged


def _resolve_paths(cfg: AttrDict, project_root: Path) -> None:
    paths = cfg.get("paths")
    if paths is None:
        paths = AttrDict()
        cfg["paths"] = paths
    cfg["paths"]["_root"] = str(project_root)
    for key in _RESOLVABLE_PATH_KEYS:
        value = paths.get(key)
        if value is None:
            continue
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = project_root / p
        cfg["paths"][key] = str(p)


def _validate(cfg: AttrDict) -> None:
    errors: list[str] = []

    if cfg.audio.sample_rate <= 0:
        errors.append("audio.sample_rate must be > 0")
    if cfg.audio.clip_duration_ms <= cfg.features.window_size_ms:
        errors.append("audio.clip_duration_ms must exceed features.window_size_ms")
    if cfg.features.backend not in ALLOWED_FEATURE_BACKENDS:
        errors.append(
            f"features.backend must be one of {sorted(ALLOWED_FEATURE_BACKENDS)}"
        )
    if cfg.model.architecture not in ALLOWED_ARCHITECTURES:
        errors.append(
            f"model.architecture must be one of {sorted(ALLOWED_ARCHITECTURES)}"
        )
    if cfg.tts.engine not in ALLOWED_TTS_ENGINES:
        errors.append(f"tts.engine must be one of {sorted(ALLOWED_TTS_ENGINES)}")

    splits = cfg.dataset.splits
    total = float(splits.train) + float(splits.val) + float(splits.test)
    if abs(total - 1.0) > 1e-6:
        errors.append(f"dataset.splits must sum to 1.0 (got {total:.4f})")

    if errors:
        raise ValueError(
            "Invalid configuration:\n  - " + "\n  - ".join(errors)
        )


def load_config(
    path: str | Path | None = None, smoke: bool = False
) -> AttrDict:
    """Load, normalise, and validate the pipeline configuration.

    Args:
        path: Path to a YAML config. Defaults to ``config/hey_zen.yaml``.
        smoke: When ``True``, apply the ``smoke:`` overrides for a fast run.

    Returns:
        An :class:`AttrDict` with absolute paths under ``cfg.paths`` and the
        resolved project root at ``cfg.paths._root``.
    """
    config_path = (Path(path) if path else DEFAULT_CONFIG_PATH).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if smoke:
        raw = _apply_smoke(raw)

    cfg = AttrDict(raw)
    _resolve_paths(cfg, project_root=config_path.parent.parent)
    _validate(cfg)
    cfg["_config_path"] = str(config_path)
    cfg["_smoke"] = bool(smoke)
    return cfg
