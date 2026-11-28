"""Shared constants and dataclasses for Kronos integration."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

RAW_FEATURE_COLS = ["open", "high", "low", "close", "volume", "amount"]
TIME_FEATURE_COLS = ["minute", "hour", "weekday", "day", "month"]
DEFAULT_HORIZONS = [1, 5, 10]
DEFAULT_LABEL_COLS = ["label_1d", "label_5d", "label_10d"]


@dataclass(slots=True)
class KronosUpstreamModules:
    """Resolved Kronos runtime modules."""

    Kronos: Any
    KronosTokenizer: Any
    KronosPredictor: Any


@dataclass(slots=True)
class ZeroShotResult:
    """Prediction artifacts and evaluation summary for a Kronos inference run."""

    run_dir: str
    prediction_paths: dict[str, str]
    eval_summary: dict[str, Any]


@dataclass(slots=True)
class FinetuneResult:
    """Artifacts produced by a Kronos finetune run."""

    run_dir: str
    tokenizer_path: str
    predictor_path: str
    train_summary: dict[str, Any]
    prediction_paths: dict[str, str]
    eval_summary: dict[str, Any]


@dataclass(slots=True)
class InstrumentPanel:
    """Cached per-instrument panel for inference."""

    frame: pd.DataFrame
    datetimes: np.ndarray
    split_values: np.ndarray
    label_values: np.ndarray
    raw_feature_valid: np.ndarray


@dataclass(slots=True)
class WindowDescriptor:
    """Reference to one inference sample window."""

    instrument: str
    target_index: int


KronosRuntimeModules = KronosUpstreamModules


def infer_default_max_context(model_path_or_name: str) -> int:
    """Infer Kronos context length from local directory name or model id."""
    name = str(model_path_or_name).lower()
    if "mini" in name:
        return 2048
    return 512


def resolve_label_index_map(horizons: list[int]) -> dict[int, int]:
    """Map requested horizons onto the available label columns."""
    default_index_map = {int(horizon): idx for idx, horizon in enumerate(DEFAULT_HORIZONS)}
    missing = [int(horizon) for horizon in horizons if int(horizon) not in default_index_map]
    if missing:
        raise ValueError(
            "Requested horizons are not available in the feature panel labels: "
            f"{sorted(missing)}. Supported horizons: {DEFAULT_HORIZONS}"
        )
    return {int(horizon): default_index_map[int(horizon)] for horizon in horizons}


def seed_everything(seed: int) -> None:
    """Seed common RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


__all__ = [
    "DEFAULT_HORIZONS",
    "DEFAULT_LABEL_COLS",
    "FinetuneResult",
    "InstrumentPanel",
    "KronosUpstreamModules",
    "KronosRuntimeModules",
    "RAW_FEATURE_COLS",
    "TIME_FEATURE_COLS",
    "WindowDescriptor",
    "ZeroShotResult",
    "infer_default_max_context",
    "resolve_label_index_map",
    "seed_everything",
]
