"""Post-hoc checkpoint trajectory audit for PyTorch benchmark runs.

The audit is deliberately separate from training. Test metrics are written as
diagnostic-only artifacts and cannot influence best-checkpoint selection.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from factor_kernel.metrics import compute_daily_correlation
from factor_kernel.schemas import validate_feature_panel_for_eval
from model_bench.evaluation.config import resolve_eval_defaults
from model_bench.evaluation.evaluator import evaluate_all
from model_bench.evaluation.io import load_feature_panel
from model_bench.evaluation.pipeline import _load_optional_benchmark_panel

from .adapters import build_adapter
from .config import resolve_train_defaults
from .datasets import build_dataloaders, build_torch_datasets
from .io import load_checkpoint, load_dataset_npz, save_prediction_frame
from .losses import build_loss
from .model_loader import build_model_from_config
from .schemas import (
    summarize_dataset_meta,
    validate_batch_dict,
    validate_prediction_frame,
    validate_training_dataset,
)
from .trainer import resolve_torch_device

DEFAULT_RECENT_WINDOWS = (20, 60)
DEFAULT_SPLITS = ("valid", "test")


def run_checkpoint_trajectory_audit(
    run_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    splits: Iterable[str] = DEFAULT_SPLITS,
    checkpoint_pattern: str = "epoch_*.pt",
    device: str | None = None,
    include_backtest: bool = False,
    recent_windows: Iterable[int] = DEFAULT_RECENT_WINDOWS,
    save_predictions: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Replay retained checkpoints and persist validation-test diagnostics."""

    source_run_dir = Path(run_dir).resolve()
    resolved_config_path = source_run_dir / "resolved_config.yaml"
    if not resolved_config_path.is_file():
        raise ValueError(f"Resolved config does not exist: {resolved_config_path}")

    config = _load_resolved_config(resolved_config_path)
    resolved = resolve_train_defaults(config)
    train_cfg = resolved["train"]
    if str(train_cfg.get("backend", "pytorch")).strip().lower() != "pytorch":
        raise ValueError("Checkpoint trajectory audit currently supports train.backend='pytorch'.")
    if device is not None:
        resolved.setdefault("runtime", {})["device"] = str(device)

    normalized_splits = tuple(dict.fromkeys(_normalize_split_name(split) for split in splits))
    if not normalized_splits:
        raise ValueError("At least one audit split is required.")

    windows = tuple(sorted({int(window) for window in recent_windows}))
    if any(window <= 0 for window in windows):
        raise ValueError("recent_windows must contain positive integers.")

    checkpoints = sorted((source_run_dir / "checkpoints" / "epochs").glob(checkpoint_pattern))
    if not checkpoints:
        raise ValueError(
            "No retained epoch checkpoints found under "
            f"{source_run_dir / 'checkpoints' / 'epochs'} matching {checkpoint_pattern!r}. "
            "Run training with train.checkpointing.retain_epochs=true."
        )

    audit_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else source_run_dir / "checkpoint_audit"
    )
    audit_dir.mkdir(parents=True, exist_ok=True)
    if save_predictions:
        (audit_dir / "predictions").mkdir(parents=True, exist_ok=True)

    audit_logger = logger or logging.getLogger("model_bench.checkpoint_audit")
    dataset = load_dataset_npz(
        str(resolved["outputs"]["dataset_path"]),
        lazy=bool(train_cfg.get("lazy_load_dataset", False)),
    )
    validate_training_dataset(dataset)
    dataset_meta = summarize_dataset_meta(dataset)
    datasets = build_torch_datasets(dataset)
    missing_splits = sorted(set(normalized_splits) - set(datasets))
    if missing_splits:
        raise ValueError(f"Dataset does not contain requested audit splits: {missing_splits}")

    audit_train_cfg = deepcopy(train_cfg)
    audit_train_cfg["shuffle_train"] = False
    loaders = build_dataloaders(datasets, audit_train_cfg)

    model, resolved_model_cfg = build_model_from_config(
        train_cfg["model"],
        dataset_meta=dataset_meta,
    )
    label_cols = list(dataset_meta["label_cols"])
    adapter = build_adapter(resolved_model_cfg["family"], label_cols=label_cols)
    adapter.validate_model(model)
    loss_fn = build_loss(train_cfg["loss"])
    torch_device = resolve_torch_device(resolved["runtime"])
    model = model.to(torch_device)

    eval_resolved = resolve_eval_defaults(resolved)
    eval_cfg = eval_resolved["eval"]
    eval_cfg["enabled"] = True
    eval_cfg.setdefault("plots", {})["enabled"] = False
    if not include_backtest:
        eval_cfg.setdefault("backtest", {})["enabled"] = False

    feature_panel_df = None
    if eval_cfg.get("load_feature_panel", False):
        feature_panel_path = eval_cfg.get("feature_panel_path") or resolved.get("outputs", {}).get(
            "feature_panel_path"
        )
        if not feature_panel_path:
            raise ValueError(
                "Checkpoint audit requires a feature panel because "
                "eval.load_feature_panel=true, but no path is configured."
            )
        feature_panel_df = load_feature_panel(feature_panel_path)
        validate_feature_panel_for_eval(feature_panel_df)

    epoch_metric_rows: list[dict[str, Any]] = []
    daily_metric_frames: list[pd.DataFrame] = []
    benchmark_panel_df = None
    rankic_fallback_warning_emitted = False
    audited_epochs: list[int] = []
    checkpoint_by_epoch: dict[int, Path] = {}
    config_digest = str(resolved.get("runtime", {}).get("config_digest", ""))

    for checkpoint_path in checkpoints:
        checkpoint = load_checkpoint(str(checkpoint_path), map_location=str(torch_device))
        _validate_checkpoint_identity(checkpoint, checkpoint_path, config_digest=config_digest)
        epoch = int(checkpoint["epoch"])
        audited_epochs.append(epoch)
        checkpoint_by_epoch[epoch] = checkpoint_path
        model.load_state_dict(checkpoint["model_state_dict"])

        prediction_frames: dict[str, pd.DataFrame] = {}
        split_losses: dict[str, float] = {}
        for split in normalized_splits:
            prediction, loss = _predict_and_measure_loss(
                model=model,
                loader=loaders[split],
                adapter=adapter,
                loss_fn=loss_fn,
                device=torch_device,
                split=split,
                model_name=str(resolved_model_cfg["name"]),
                run_id=source_run_dir.name,
                label_cols=label_cols,
            )
            prediction_frames[split] = prediction
            split_losses[split] = loss
            if save_predictions:
                save_prediction_frame(
                    prediction,
                    str(audit_dir / "predictions" / f"epoch_{epoch:04d}_{split}.parquet"),
                )

        if benchmark_panel_df is None:
            benchmark_panel_df = _load_optional_benchmark_panel(
                eval_resolved,
                prediction_frames=prediction_frames,
                feature_panel_df=feature_panel_df,
            )

        evaluation = evaluate_all(
            prediction_frames=prediction_frames,
            eval_config=eval_cfg,
            feature_panel_df=feature_panel_df,
            benchmark_panel_df=benchmark_panel_df,
        )

        if not rankic_fallback_warning_emitted:
            missing_horizons = _missing_rankic_horizons(
                prediction_frames,
                evaluation["rankic_frames"],
            )
            if missing_horizons:
                audit_logger.warning(
                    "Canonical RankIC is unavailable for horizon(s) %s; "
                    "falling back to kernel Spearman computation.",
                    ", ".join(missing_horizons),
                )
            rankic_fallback_warning_emitted = True

        for split, prediction in prediction_frames.items():
            daily = build_daily_checkpoint_metrics(
                prediction,
                rankic_frame=evaluation["rankic_frames"].get(split),
            )
            portfolio = evaluation["portfolio_frames"].get(split)
            daily = _merge_portfolio_daily_metrics(daily, portfolio)
            daily.insert(0, "checkpoint", str(checkpoint_path))
            daily.insert(0, "epoch", epoch)
            daily.insert(0, "split", split)
            daily_metric_frames.append(daily)

            epoch_metric_rows.append(
                _metric_row(
                    epoch=epoch,
                    checkpoint_path=checkpoint_path,
                    split=split,
                    group="predictive",
                    metric="loss",
                    horizon="all",
                    value=split_losses[split],
                )
            )
            epoch_metric_rows.extend(
                summarize_daily_checkpoint_metrics(
                    daily,
                    epoch=epoch,
                    checkpoint_path=checkpoint_path,
                    split=split,
                    recent_windows=windows,
                )
            )
            epoch_metric_rows.extend(
                _flatten_metric_mapping(
                    evaluation["error_metrics"].get(split, {}),
                    epoch=epoch,
                    checkpoint_path=checkpoint_path,
                    split=split,
                    group="error",
                )
            )
            epoch_metric_rows.extend(
                _flatten_metric_mapping(
                    evaluation["backtest_metrics"].get(split, {}),
                    epoch=epoch,
                    checkpoint_path=checkpoint_path,
                    split=split,
                    group="strategy",
                )
            )
            epoch_metric_rows.extend(
                _flatten_metric_mapping(
                    evaluation["diagnostic_metrics"].get(split, {}),
                    epoch=epoch,
                    checkpoint_path=checkpoint_path,
                    split=split,
                    group="strategy_diagnostic",
                )
            )

        audit_logger.info(
            "Audited checkpoint epoch=%d (%d/%d)",
            epoch,
            len(audited_epochs),
            len(checkpoints),
        )

    epoch_metrics = pd.DataFrame(epoch_metric_rows)
    history_rows = _load_training_history_rows(
        source_run_dir,
        audited_epochs=set(audited_epochs),
        checkpoint_by_epoch=checkpoint_by_epoch,
    )
    if history_rows:
        epoch_metrics = pd.concat([epoch_metrics, pd.DataFrame(history_rows)], ignore_index=True)
    epoch_metrics = epoch_metrics.sort_values(
        ["epoch", "split", "metric_group", "metric", "horizon"],
        kind="stable",
    ).reset_index(drop=True)

    daily_metrics = (
        pd.concat(daily_metric_frames, ignore_index=True) if daily_metric_frames else pd.DataFrame()
    )
    relationships = compute_preregistered_relationships(
        epoch_metrics,
        strategy_horizon=str(eval_cfg.get("backtest", {}).get("horizon", "1d")),
        recent_windows=windows,
    )
    rank_consistency = compute_rank_consistency(epoch_metrics)

    epoch_metrics_path = audit_dir / "epoch_metrics.parquet"
    daily_metrics_path = audit_dir / "daily_metrics.parquet"
    relationships_path = audit_dir / "correlations.parquet"
    rank_consistency_path = audit_dir / "rank_consistency.parquet"
    epoch_metrics.to_parquet(epoch_metrics_path, index=False)
    daily_metrics.to_parquet(daily_metrics_path, index=False)
    relationships.to_parquet(relationships_path, index=False)
    rank_consistency.to_parquet(rank_consistency_path, index=False)

    summary = {
        "diagnostic_only": True,
        "source_run_dir": str(source_run_dir),
        "source_config_digest": config_digest or None,
        "device": str(torch_device),
        "splits": list(normalized_splits),
        "epochs": audited_epochs,
        "checkpoint_pattern": checkpoint_pattern,
        "include_backtest": bool(include_backtest),
        "recent_windows": list(windows),
        "save_predictions": bool(save_predictions),
        "warning": (
            "Test metrics are post-hoc diagnostics. They must not be used to select or "
            "promote a checkpoint from this run."
        ),
        "artifacts": {
            "epoch_metrics": str(epoch_metrics_path),
            "daily_metrics": str(daily_metrics_path),
            "correlations": str(relationships_path),
            "rank_consistency": str(rank_consistency_path),
        },
    }
    summary_path = audit_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, default=str)
    summary["summary_path"] = str(summary_path)
    return summary


def _missing_rankic_horizons(
    prediction_frames: dict[str, pd.DataFrame],
    rankic_frames: dict[str, pd.DataFrame],
) -> list[str]:
    """Return prediction horizons absent from all canonical RankIC frames."""
    requested = {
        str(horizon)
        for prediction in prediction_frames.values()
        for horizon in prediction["horizon"].dropna().unique()
    }
    available = {
        str(horizon)
        for rankic in rankic_frames.values()
        if rankic is not None and not rankic.empty and "horizon" in rankic.columns
        for horizon in rankic["horizon"].dropna().unique()
    }
    return sorted(requested - available)


def build_daily_checkpoint_metrics(
    prediction_df: pd.DataFrame,
    *,
    rankic_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build daily Pearson IC, canonical RankIC, coverage, and dispersion diagnostics.

    When ``rankic_frame`` contains a horizon, its RankIC values are reused verbatim
    from ``evaluate_all`` so this audit cannot silently diverge from the kernel metric
    contract. A missing horizon falls back to the same kernel Spearman primitive with
    a warning; missing dates inside a present horizon remain missing.
    """

    validate_prediction_frame(prediction_df)
    work = prediction_df.copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["pred"] = pd.to_numeric(work["pred"], errors="coerce")
    work["target"] = pd.to_numeric(work["target"], errors="coerce")
    finite = np.isfinite(work["pred"].to_numpy()) & np.isfinite(work["target"].to_numpy())
    work = work.loc[finite].copy()
    if work.empty:
        return pd.DataFrame(
            columns=[
                "datetime",
                "horizon",
                "observation_count",
                "pred_dispersion",
                "target_dispersion",
                "ic",
                "rankic",
            ]
        )

    canonical_rankic: pd.DataFrame | None = None
    if rankic_frame is not None:
        required_rankic_cols = {"datetime", "horizon", "rankic"}
        missing_rankic_cols = required_rankic_cols - set(rankic_frame.columns)
        if rankic_frame.empty:
            canonical_rankic = pd.DataFrame(columns=["datetime", "horizon", "rankic"])
        elif missing_rankic_cols:
            raise ValueError(
                f"rankic_frame is missing required columns: {sorted(missing_rankic_cols)}"
            )
        else:
            canonical_rankic = rankic_frame.loc[:, ["datetime", "horizon", "rankic"]].copy()
            canonical_rankic["datetime"] = pd.to_datetime(canonical_rankic["datetime"])
            canonical_rankic["horizon"] = canonical_rankic["horizon"].astype(str)
            canonical_rankic = canonical_rankic.drop_duplicates(
                ["datetime", "horizon"], keep="last"
            )

    frames: list[pd.DataFrame] = []
    for horizon, group in work.groupby("horizon", sort=True):
        grouped = group.groupby("datetime", sort=True)
        base = grouped.agg(
            observation_count=("pred", "size"),
            pred_dispersion=("pred", lambda values: float(np.std(values, ddof=0))),
            target_dispersion=("target", lambda values: float(np.std(values, ddof=0))),
        )
        base["ic"] = compute_daily_correlation(
            group["pred"],
            group["target"],
            dates=group["datetime"],
            method="pearson",
            min_observations=2,
        )
        horizon_rankic = None
        if canonical_rankic is not None:
            horizon_rankic = canonical_rankic.loc[canonical_rankic["horizon"] == str(horizon)]
        if horizon_rankic is None or horizon_rankic.empty:
            base["rankic"] = compute_daily_correlation(
                group["pred"],
                group["target"],
                dates=group["datetime"],
                method="spearman",
                min_observations=2,
            )
            base = base.reset_index()
        else:
            base = base.reset_index()
            base["horizon"] = str(horizon)
            base = base.merge(
                horizon_rankic,
                on=["datetime", "horizon"],
                how="left",
                validate="one_to_one",
            )
        if "horizon" not in base.columns:
            base["horizon"] = str(horizon)
        frames.append(base)

    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["horizon", "datetime"], kind="stable")
        .reset_index(drop=True)
    )


def summarize_daily_checkpoint_metrics(
    daily: pd.DataFrame,
    *,
    epoch: int,
    checkpoint_path: str | Path,
    split: str,
    recent_windows: Iterable[int] = DEFAULT_RECENT_WINDOWS,
) -> list[dict[str, Any]]:
    """Summarize daily diagnostics into tidy epoch-level metric rows."""

    rows: list[dict[str, Any]] = []
    groups: list[tuple[str, pd.DataFrame]] = [
        (str(horizon), group.sort_values("datetime"))
        for horizon, group in daily.groupby("horizon", sort=True)
    ]
    if not daily.empty:
        aggregate = (
            daily.groupby("datetime", sort=True)
            .agg(
                observation_count=("observation_count", "sum"),
                pred_dispersion=("pred_dispersion", "mean"),
                target_dispersion=("target_dispersion", "mean"),
                ic=("ic", "mean"),
                rankic=("rankic", "mean"),
            )
            .reset_index()
        )
        groups.append(("all", aggregate))

    for horizon, group in groups:
        for metric in ("ic", "rankic"):
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            mean = float(values.mean())
            std = float(values.std(ddof=0))
            summaries = {
                f"{metric}_mean": mean,
                f"{metric}_std": std,
                f"{metric}_ir": mean / std if std > 1.0e-12 else 0.0,
                f"{metric}_positive_ratio": float((values > 0).mean()),
                f"{metric}_worst_20d_mean": _worst_rolling_mean(values, window=20),
            }
            for window in recent_windows:
                summaries[f"{metric}_mean_recent_{int(window)}"] = float(
                    values.tail(int(window)).mean()
                )
            for name, value in summaries.items():
                rows.append(
                    _metric_row(
                        epoch=epoch,
                        checkpoint_path=checkpoint_path,
                        split=split,
                        group="predictive",
                        metric=name,
                        horizon=horizon,
                        value=value,
                    )
                )

        scalar_summaries = {
            "observation_count": float(group["observation_count"].sum()),
            "date_count": float(group["datetime"].nunique()),
            "pred_dispersion_mean": float(group["pred_dispersion"].mean()),
            "target_dispersion_mean": float(group["target_dispersion"].mean()),
        }
        for name, value in scalar_summaries.items():
            rows.append(
                _metric_row(
                    epoch=epoch,
                    checkpoint_path=checkpoint_path,
                    split=split,
                    group="context",
                    metric=name,
                    horizon=horizon,
                    value=value,
                )
            )
    return rows


def compute_preregistered_relationships(
    epoch_metrics: pd.DataFrame,
    *,
    strategy_horizon: str = "1d",
    recent_windows: Iterable[int] = DEFAULT_RECENT_WINDOWS,
) -> pd.DataFrame:
    """Compute the small, predeclared set of validation-test relationships."""

    relationships: list[dict[str, str]] = [
        {
            "name": "valid_loss_to_test_loss",
            "left_split": "valid",
            "left_metric": "loss",
            "left_horizon": "all",
            "right_split": "test",
            "right_metric": "loss",
            "right_horizon": "all",
            "left_transform": "identity",
        }
    ]
    predictive_horizons = sorted(
        set(
            epoch_metrics.loc[
                (epoch_metrics["split"].isin(["valid", "test"]))
                & (epoch_metrics["metric"].isin(["ic_mean", "rankic_mean"])),
                "horizon",
            ].astype(str)
        )
    )
    for horizon in predictive_horizons:
        for metric in ("ic_mean", "rankic_mean"):
            relationships.append(
                {
                    "name": f"valid_{metric}_{horizon}_to_test_{metric}_{horizon}",
                    "left_split": "valid",
                    "left_metric": metric,
                    "left_horizon": horizon,
                    "right_split": "test",
                    "right_metric": metric,
                    "right_horizon": horizon,
                    "left_transform": "identity",
                }
            )

    strategy_metric = "top_information_ratio"
    relationships.extend(
        [
            {
                "name": "valid_neg_loss_to_test_ic",
                "left_split": "valid",
                "left_metric": "loss",
                "left_horizon": "all",
                "right_split": "test",
                "right_metric": "ic_mean",
                "right_horizon": strategy_horizon,
                "left_transform": "negate",
            },
            {
                "name": "valid_ic_to_test_information_ratio",
                "left_split": "valid",
                "left_metric": "ic_mean",
                "left_horizon": strategy_horizon,
                "right_split": "test",
                "right_metric": strategy_metric,
                "right_horizon": "all",
                "left_transform": "identity",
            },
            {
                "name": "valid_rankic_to_test_information_ratio",
                "left_split": "valid",
                "left_metric": "rankic_mean",
                "left_horizon": strategy_horizon,
                "right_split": "test",
                "right_metric": strategy_metric,
                "right_horizon": "all",
                "left_transform": "identity",
            },
            {
                "name": "test_rankic_to_test_information_ratio",
                "left_split": "test",
                "left_metric": "rankic_mean",
                "left_horizon": strategy_horizon,
                "right_split": "test",
                "right_metric": strategy_metric,
                "right_horizon": "all",
                "left_transform": "identity",
            },
        ]
    )
    for window in recent_windows:
        relationships.extend(
            [
                {
                    "name": f"valid_recent_{window}_ic_to_test_ic",
                    "left_split": "valid",
                    "left_metric": f"ic_mean_recent_{int(window)}",
                    "left_horizon": strategy_horizon,
                    "right_split": "test",
                    "right_metric": "ic_mean",
                    "right_horizon": strategy_horizon,
                    "left_transform": "identity",
                },
                {
                    "name": f"valid_recent_{window}_rankic_to_test_information_ratio",
                    "left_split": "valid",
                    "left_metric": f"rankic_mean_recent_{int(window)}",
                    "left_horizon": strategy_horizon,
                    "right_split": "test",
                    "right_metric": strategy_metric,
                    "right_horizon": "all",
                    "left_transform": "identity",
                },
            ]
        )

    rows: list[dict[str, Any]] = []
    for relationship in relationships:
        left = _metric_series(
            epoch_metrics,
            split=relationship["left_split"],
            metric=relationship["left_metric"],
            horizon=relationship["left_horizon"],
        )
        right = _metric_series(
            epoch_metrics,
            split=relationship["right_split"],
            metric=relationship["right_metric"],
            horizon=relationship["right_horizon"],
        )
        aligned = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
        if relationship["left_transform"] == "negate":
            aligned["left"] = -aligned["left"]

        row: dict[str, Any] = {**relationship, "n_epochs": int(len(aligned))}
        for method in ("spearman", "pearson"):
            row[method] = (
                float(aligned["left"].corr(aligned["right"], method=method))
                if len(aligned) >= 3
                else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def compute_rank_consistency(
    epoch_metrics: pd.DataFrame,
    *,
    top_fraction: float = 0.20,
) -> pd.DataFrame:
    """Measure validation-test top-quantile overlap for like-for-like metrics."""

    if not 0.0 < float(top_fraction) <= 1.0:
        raise ValueError("top_fraction must be in (0, 1].")

    rows: list[dict[str, Any]] = []
    candidates = epoch_metrics[
        (epoch_metrics["split"].isin(["valid", "test"]))
        & (epoch_metrics["metric"].isin(["loss", "ic_mean", "rankic_mean"]))
    ][["metric", "horizon"]].drop_duplicates()
    for candidate in candidates.itertuples(index=False):
        metric = str(candidate.metric)
        horizon = str(candidate.horizon)
        valid = _metric_series(epoch_metrics, split="valid", metric=metric, horizon=horizon)
        test = _metric_series(epoch_metrics, split="test", metric=metric, horizon=horizon)
        aligned = pd.concat([valid.rename("valid"), test.rename("test")], axis=1).dropna()
        if aligned.empty:
            continue
        higher_is_better = metric != "loss"
        count = max(1, int(math.ceil(len(aligned) * float(top_fraction))))
        valid_top = set(
            aligned["valid"].nlargest(count).index
            if higher_is_better
            else aligned["valid"].nsmallest(count).index
        )
        test_top = set(
            aligned["test"].nlargest(count).index
            if higher_is_better
            else aligned["test"].nsmallest(count).index
        )
        rows.append(
            {
                "metric": metric,
                "horizon": horizon,
                "n_epochs": int(len(aligned)),
                "top_fraction": float(top_fraction),
                "top_count": count,
                "overlap_count": len(valid_top & test_top),
                "overlap_ratio": float(len(valid_top & test_top) / count),
                "higher_is_better": higher_is_better,
            }
        )
    return pd.DataFrame(rows)


def _predict_and_measure_loss(
    *,
    model: torch.nn.Module,
    loader,
    adapter,
    loss_fn,
    device: torch.device,
    split: str,
    model_name: str,
    run_id: str,
    label_cols: list[str],
) -> tuple[pd.DataFrame, float]:
    model.eval()
    frames: list[pd.DataFrame] = []
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for raw_batch in loader:
            validate_batch_dict(raw_batch)
            batch = adapter.prepare_batch(raw_batch, device=device)
            outputs = adapter.forward(model, batch)
            loss = loss_fn(outputs, batch)
            batch_size = int(adapter.extract_targets(batch).shape[0])
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            frames.append(
                adapter.to_prediction_frame(
                    outputs=outputs,
                    batch=batch,
                    split=split,
                    model_name=model_name,
                    run_id=run_id,
                    label_cols=label_cols,
                )
            )

    if not frames:
        raise ValueError(f"Audit split {split!r} produced no prediction rows.")
    prediction = pd.concat(frames, ignore_index=True)
    validate_prediction_frame(prediction)
    return prediction, total_loss / max(total_samples, 1)


def _merge_portfolio_daily_metrics(
    daily: pd.DataFrame,
    portfolio: pd.DataFrame | None,
) -> pd.DataFrame:
    if portfolio is None or portfolio.empty:
        return daily
    frame = portfolio.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    if "horizon" not in frame.columns:
        frame["horizon"] = "all"
    frame["horizon"] = frame["horizon"].astype(str)
    numeric_columns = [
        column
        for column in frame.columns
        if column not in {"datetime", "horizon", "strategy_mode"}
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    keep = ["datetime", "horizon", *numeric_columns]
    frame = frame[keep].drop_duplicates(["datetime", "horizon"], keep="last")
    return daily.merge(frame, how="left", on=["datetime", "horizon"])


def _flatten_metric_mapping(
    metrics: dict[str, Any],
    *,
    epoch: int,
    checkpoint_path: str | Path,
    split: str,
    group: str,
) -> list[dict[str, Any]]:
    rows = []
    for raw_name, raw_value in metrics.items():
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        metric, horizon = _split_metric_horizon(str(raw_name))
        rows.append(
            _metric_row(
                epoch=epoch,
                checkpoint_path=checkpoint_path,
                split=split,
                group=group,
                metric=metric,
                horizon=horizon,
                value=value,
            )
        )
    return rows


def _metric_row(
    *,
    epoch: int,
    checkpoint_path: str | Path,
    split: str,
    group: str,
    metric: str,
    horizon: str,
    value: float,
) -> dict[str, Any]:
    return {
        "epoch": int(epoch),
        "checkpoint": str(checkpoint_path),
        "split": str(split),
        "metric_group": str(group),
        "metric": str(metric),
        "horizon": str(horizon),
        "value": float(value),
    }


def _metric_series(
    frame: pd.DataFrame,
    *,
    split: str,
    metric: str,
    horizon: str,
) -> pd.Series:
    selected = frame[
        (frame["split"].astype(str) == str(split))
        & (frame["metric"].astype(str) == str(metric))
        & (frame["horizon"].astype(str) == str(horizon))
    ][["epoch", "value"]].drop_duplicates("epoch", keep="last")
    if selected.empty:
        return pd.Series(dtype=np.float64)
    return selected.set_index("epoch")["value"].astype(float).sort_index()


def _load_training_history_rows(
    run_dir: Path,
    *,
    audited_epochs: set[int],
    checkpoint_by_epoch: dict[int, Path],
) -> list[dict[str, Any]]:
    path = run_dir / "metrics" / "train_metrics.json"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    rows: list[dict[str, Any]] = []
    for split, history_key in (("train", "train_history"), ("valid", "val_history")):
        for record in payload.get(history_key, []):
            epoch = int(record["epoch"])
            if epoch not in audited_epochs:
                continue
            checkpoint_path = checkpoint_by_epoch[epoch]
            for metric, value in record.items():
                if metric == "epoch":
                    continue
                try:
                    numeric_value = float(value)
                except (TypeError, ValueError):
                    continue
                rows.append(
                    _metric_row(
                        epoch=epoch,
                        checkpoint_path=checkpoint_path,
                        split=split,
                        group="optimization_history",
                        metric=f"optimization_{metric}",
                        horizon="all",
                        value=numeric_value,
                    )
                )
    return rows


def _validate_checkpoint_identity(
    checkpoint: dict[str, Any],
    checkpoint_path: Path,
    *,
    config_digest: str,
) -> None:
    if "epoch" not in checkpoint or "model_state_dict" not in checkpoint:
        raise ValueError(f"Malformed epoch checkpoint: {checkpoint_path}")
    if checkpoint.get("diagnostic_only") is not True:
        raise ValueError(
            "Checkpoint is not marked diagnostic_only and cannot be trajectory-audited: "
            f"{checkpoint_path}"
        )
    checkpoint_digest = str(checkpoint.get("config_digest", ""))
    if config_digest and checkpoint_digest and checkpoint_digest != config_digest:
        raise ValueError(
            f"Checkpoint config digest mismatch for {checkpoint_path}: "
            f"{checkpoint_digest} != {config_digest}"
        )


def _load_resolved_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Resolved config must contain a mapping: {path}")
    return payload


def _normalize_split_name(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized in {"val", "validation"}:
        return "valid"
    return normalized


def _split_metric_horizon(name: str) -> tuple[str, str]:
    if "/" not in name:
        return name, "all"
    metric, horizon = name.rsplit("/", 1)
    return metric, horizon


def _worst_rolling_mean(values: pd.Series, *, window: int) -> float:
    if values.empty:
        return float("nan")
    min_periods = min(int(window), len(values))
    return float(values.rolling(int(window), min_periods=min_periods).mean().min())
