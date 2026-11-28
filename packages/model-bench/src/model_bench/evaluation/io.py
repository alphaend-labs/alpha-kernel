"""Evaluation artifact I/O helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from model_bench.core.context import RunContext
from model_bench.data.qlib_alpha158 import _flatten_columns, _normalize_index, init_qlib


def load_prediction_frame(path: str | Path) -> pd.DataFrame:
    """Load a prediction parquet artifact."""
    in_path = Path(path)
    if not in_path.exists():
        raise ValueError(f"Prediction parquet does not exist: {in_path}")
    return pd.read_parquet(in_path)


def load_feature_panel(path: str | Path) -> pd.DataFrame:
    """Load a feature panel parquet artifact."""
    in_path = Path(path)
    if not in_path.exists():
        raise ValueError(f"Feature panel parquet does not exist: {in_path}")
    return pd.read_parquet(in_path)


def load_benchmark_panel(path: str | Path) -> pd.DataFrame:
    """Load an optional benchmark panel parquet artifact."""
    in_path = Path(path)
    if not in_path.exists():
        raise ValueError(f"Benchmark panel parquet does not exist: {in_path}")
    return pd.read_parquet(in_path)


def load_qlib_benchmark_panel(
    *,
    provider_uri: str,
    instrument: str,
    start_time: str,
    end_time: str,
    freq: str = "day",
    region: str = "cn",
) -> pd.DataFrame:
    """Load benchmark OHLC data from qlib for portfolio_v1 benchmark returns."""
    init_qlib(provider_uri=provider_uri, region=region)

    from qlib.data import D

    raw_df = D.features(
        instruments=[str(instrument)],
        fields=["$open", "$close"],
        start_time=start_time,
        end_time=end_time,
        freq=freq,
    )
    if raw_df is None or raw_df.empty:
        raise ValueError(
            "Benchmark dataframe is empty from qlib D.features; "
            f"instrument={instrument!r}, range={start_time}..{end_time}."
        )

    work = _flatten_columns(_normalize_index(raw_df))
    rename_map = {}
    for col in work.columns:
        normalized = str(col).lower()
        if normalized == "$open":
            rename_map[col] = "open"
        elif normalized == "$close":
            rename_map[col] = "close"
    work = work.rename(columns=rename_map)
    missing = [col for col in ["datetime", "open", "close"] if col not in work.columns]
    if missing:
        raise ValueError(f"Benchmark qlib dataframe missing columns after rename: {missing}")
    if "instrument" not in work.columns:
        work["instrument"] = str(instrument)
    return (
        work[["datetime", "instrument", "open", "close"]]
        .sort_values(["datetime"])
        .reset_index(drop=True)
    )


def save_eval_metrics(obj: dict[str, Any], path: str | Path) -> None:
    """Save JSON-serializable evaluation metrics."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=str)


def save_eval_frame(df: pd.DataFrame, path: str | Path, artifact_spec: str | None = None) -> None:
    """Persist an evaluation dataframe to parquet."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if artifact_spec is not None:
        from model_bench.core.artifact_spec import write_parquet_with_spec

        write_parquet_with_spec(df, out_path, artifact_spec)
        return
    df.to_parquet(out_path, index=False)


def resolve_prediction_paths(
    ctx: RunContext,
    eval_config: dict[str, Any],
) -> dict[str, Path]:
    """Resolve prediction parquet locations for the requested splits."""
    splits = [str(split) for split in eval_config.get("prediction_splits", ["valid", "test"])]
    explicit_paths = eval_config.get("prediction_paths", {}) or {}
    input_run_dir = eval_config.get("input_run_dir")

    if input_run_dir:
        base_dir = Path(str(input_run_dir)) / "predictions"
    else:
        base_dir = ctx.paths.predictions_dir

    resolved: dict[str, Path] = {}
    for split in splits:
        explicit = _lookup_explicit_prediction_path(explicit_paths, split)
        if explicit:
            resolved[split] = Path(explicit)
        else:
            resolved[split] = base_dir / _prediction_filename_for_split(split)
    return resolved


def resolve_feature_panel_path(config: dict[str, Any]) -> str | None:
    """Resolve an optional feature panel path for evaluation."""
    eval_cfg = config.get("eval", {})
    if eval_cfg.get("feature_panel_path"):
        return str(eval_cfg["feature_panel_path"])
    outputs_cfg = config.get("outputs", {})
    path = outputs_cfg.get("feature_panel_path")
    return str(path) if path else None


def resolve_benchmark_panel_path(config: dict[str, Any]) -> str | None:
    """Resolve an optional benchmark panel path for evaluation."""
    eval_cfg = config.get("eval", {})
    if eval_cfg.get("benchmark_panel_path"):
        return str(eval_cfg["benchmark_panel_path"])
    backtest_cfg = eval_cfg.get("backtest", {})
    if backtest_cfg.get("benchmark_panel_path"):
        return str(backtest_cfg["benchmark_panel_path"])
    return None


def _prediction_filename_for_split(split: str) -> str:
    normalized = str(split).strip().lower()
    if normalized in {"val", "valid", "validation"}:
        return "val_predictions.parquet"
    if normalized == "test":
        return "test_predictions.parquet"
    if normalized == "train":
        return "train_predictions.parquet"
    return f"{normalized}_predictions.parquet"


def _lookup_explicit_prediction_path(
    explicit_paths: dict[str, Any],
    split: str,
) -> Any:
    normalized = str(split).strip().lower()
    candidates = [normalized]
    if normalized in {"val", "valid", "validation"}:
        candidates = ["valid", "val", "validation"]
    for candidate in candidates:
        if candidate in explicit_paths:
            return explicit_paths[candidate]
    return None
