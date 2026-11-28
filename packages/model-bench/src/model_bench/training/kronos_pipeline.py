"""Prediction and finetune pipelines for vendored Kronos in model-bench."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm.auto import tqdm

from model_bench.core import build_run_context, resolve_config
from model_bench.core.context import RunContext
from model_bench.evaluation.pipeline import run_eval_pipeline
from model_bench.training.io import save_metrics, save_prediction_frame

from .kronos_common import (
    DEFAULT_HORIZONS,
    RAW_FEATURE_COLS,
    FinetuneResult,
    WindowDescriptor,
    ZeroShotResult,
    infer_default_max_context,
    resolve_label_index_map,
)
from .kronos_datasets import (
    build_candidate_buckets,
    build_instrument_panels,
    load_feature_panel,
    resolve_feature_panel_path_from_config,
)
from .kronos_provider import load_kronos_runtime_modules, resolve_local_kronos_paths
from .kronos_trainer import (
    train_kronos_predictor_on_feature_panel,
    train_kronos_tokenizer_on_feature_panel,
)


def _as_int(value: Any) -> int:
    """Coerce a config value to int, narrowing the Any | None the checker infers from .get()."""
    return int(value)


@dataclass(slots=True)
class KronosZeroShotPipelineConfig:
    """Configuration for the vendored Kronos zero-shot pipeline."""

    config_path: str
    artifact_root: str
    models_root: str
    model_size: str = "small"
    model_path: str | None = None
    tokenizer_path: str | None = None
    feature_panel: str | None = None
    experiment_name: str | None = None
    run_name: str | None = None
    device: str = "auto"
    split_names: list[str] = field(default_factory=lambda: ["valid", "test"])
    horizon_values: list[int] = field(default_factory=lambda: [1, 5, 10])
    lookback_window: int | None = None
    pred_len: int | None = None
    batch_size: int = 32
    sample_count: int = 1
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.9
    max_context: int | None = None
    max_dates_per_split: int | None = None
    max_instruments_per_date: int | None = None
    verbose: bool = False
    show_progress: bool = True


@dataclass(slots=True)
class KronosFinetunePipelineConfig:
    """Configuration for the vendored Kronos finetune pipeline."""

    config_path: str
    artifact_root: str
    models_root: str
    model_size: str = "small"
    model_path: str | None = None
    tokenizer_path: str | None = None
    feature_panel: str | None = None
    experiment_name: str | None = None
    run_name: str | None = None
    device: str = "auto"
    init_mode: str = "pretrained"
    split_names: list[str] = field(default_factory=lambda: ["valid", "test"])
    horizon_values: list[int] = field(default_factory=lambda: [1, 5, 10])
    lookback_window: int | None = None
    pred_len: int | None = None
    batch_size: int = 16
    tokenizer_epochs: int = 3
    predictor_epochs: int = 3
    tokenizer_lr: float = 2.0e-4
    predictor_lr: float = 2.0e-4
    weight_decay: float = 1.0e-4
    clip: float = 5.0
    seed: int = 42
    max_train_windows: int | None = None
    max_val_windows: int | None = None
    max_dates_per_split: int | None = None
    max_instruments_per_date: int | None = None
    sample_count: int = 1
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.9
    max_context: int | None = None
    verbose: bool = False
    show_progress: bool = True


def parse_csv_strings(raw_value: str) -> list[str]:
    values = [item.strip() for item in str(raw_value).split(",")]
    return [item for item in values if item]


def parse_csv_ints(raw_value: str) -> list[int]:
    values = [int(item.strip()) for item in str(raw_value).split(",") if item.strip()]
    if not values:
        raise ValueError("At least one integer value is required.")
    return values


def resolve_runtime_device(raw_device: str) -> str:
    normalized = str(raw_device).strip().lower()
    if normalized != "auto":
        return raw_device

    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_eval_context(
    *,
    config_path: str | Path,
    experiment_name: str,
    root_dir: str | Path,
    run_name: str,
    feature_panel_path: str | Path,
    prediction_splits: list[str],
    layered_backtest: bool = True,
) -> Any:
    """Build a model-bench run context for prediction-only evaluation."""
    overrides = [
        f"experiment.name={experiment_name}",
        f"artifacts.root_dir={Path(root_dir).resolve()}",
        f"artifacts.run_name={run_name}",
        "train.enabled=false",
        "eval.enabled=true",
        "eval.load_feature_panel=true",
        f"eval.feature_panel_path={Path(feature_panel_path).resolve()}",
        f"eval.prediction_splits={prediction_splits}",
        f"eval.backtest.enabled={str(layered_backtest).lower()}",
    ]
    if layered_backtest:
        overrides.append("eval.backtest.engine=layered")
        overrides.append("eval.backtest.horizon=1d")
    resolved = resolve_config(config_path=config_path, overrides=overrides, stage="eval")
    return build_run_context(resolved)


def save_prediction_frames_to_ctx(
    *,
    ctx: Any,
    prediction_frames: dict[str, pd.DataFrame],
) -> dict[str, str]:
    """Persist prediction frames into the run directory."""
    saved_paths: dict[str, str] = {}
    for split_name, frame in prediction_frames.items():
        filename = (
            "val_predictions.parquet"
            if split_name == "valid"
            else f"{split_name}_predictions.parquet"
        )
        path = ctx.paths.predictions_dir / filename
        save_prediction_frame(frame, str(path))
        saved_paths[split_name] = str(path)
    return saved_paths


def run_eval_from_prediction_frames(
    *,
    ctx: Any,
    prediction_frames: dict[str, pd.DataFrame],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Save prediction frames and run model-bench evaluation."""
    prediction_paths = save_prediction_frames_to_ctx(ctx=ctx, prediction_frames=prediction_frames)
    summary = run_eval_pipeline(ctx)
    return prediction_paths, summary


def _prediction_rows_from_batch(
    *,
    pred_frames: list[pd.DataFrame],
    descriptors: list[WindowDescriptor],
    series_map,
    split_name: str,
    horizons: list[int],
    model_name: str,
    run_id: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    label_index_map = resolve_label_index_map(horizons)
    for pred_df, descriptor in zip(pred_frames, descriptors, strict=True):
        panel = series_map[descriptor.instrument]
        label_vector = panel.label_values[descriptor.target_index]
        pred_close = pred_df["close"].to_numpy(dtype="float64", copy=False)
        base_close = float(pred_close[0])
        if abs(base_close) < 1.0e-12:
            continue

        target_datetime = pd.Timestamp(panel.datetimes[descriptor.target_index])
        for horizon in horizons:
            label_idx = label_index_map[int(horizon)]
            predicted_return = float(pred_close[int(horizon)] / base_close - 1.0)
            rows.append(
                {
                    "datetime": target_datetime,
                    "instrument": descriptor.instrument,
                    "split": split_name,
                    "horizon": f"{int(horizon)}d",
                    "pred": predicted_return,
                    "target": float(label_vector[label_idx]),
                    "model_name": model_name,
                    "run_id": run_id,
                }
            )
    return rows


def _should_show_progress(show_progress: bool) -> bool:
    return bool(show_progress and sys.stderr.isatty())


def generate_zero_shot_prediction_frames(
    *,
    model_path: str | Path,
    tokenizer_path: str | Path,
    feature_panel_df: pd.DataFrame,
    split_names: list[str],
    lookback_window: int,
    pred_len: int,
    horizons: list[int] | None,
    sample_count: int,
    temperature: float,
    top_k: int,
    top_p: float,
    batch_size: int,
    max_context: int | None,
    device: str,
    model_name: str,
    run_id: str,
    max_dates_per_split: int | None = None,
    max_instruments_per_date: int | None = None,
    verbose: bool = False,
    show_progress: bool = True,
    logger: Any | None = None,
) -> dict[str, pd.DataFrame]:
    """Run vendored Kronos zero-shot inference and return model-bench prediction frames."""
    modules = load_kronos_runtime_modules()
    tokenizer = modules.KronosTokenizer.from_pretrained(str(tokenizer_path))
    model = modules.Kronos.from_pretrained(str(model_path))
    predictor = modules.KronosPredictor(
        model,
        tokenizer,
        device=device,
        max_context=int(max_context or infer_default_max_context(str(model_path))),
    )

    resolved_horizons = list(horizons or DEFAULT_HORIZONS)
    if not resolved_horizons:
        raise ValueError("At least one horizon is required.")
    required_pred_len = 1 + max(int(h) for h in resolved_horizons)
    if int(pred_len) < required_pred_len:
        raise ValueError(
            f"pred_len={pred_len} is too short for horizons={resolved_horizons}; "
            f"need at least {required_pred_len}."
        )

    series_map = build_instrument_panels(feature_panel_df)
    buckets = build_candidate_buckets(
        series_map=series_map,
        split_names=split_names,
        lookback_window=lookback_window,
        pred_len=pred_len,
        required_horizons=resolved_horizons,
        max_dates_per_split=max_dates_per_split,
        max_instruments_per_date=max_instruments_per_date,
    )

    split_batch_counts = {
        split_name: sum(
            (len(descriptors) + int(batch_size) - 1) // int(batch_size)
            for descriptors in buckets.get(split_name, {}).values()
        )
        for split_name in split_names
    }
    progress = tqdm(
        total=sum(split_batch_counts.values()),
        desc="Kronos zero-shot",
        unit="batch",
        leave=True,
        dynamic_ncols=True,
        disable=not _should_show_progress(show_progress),
    )
    try:
        out_frames: dict[str, pd.DataFrame] = {}
        for split_name in split_names:
            rows: list[dict[str, Any]] = []
            date_map = buckets.get(split_name, {})
            if logger is not None:
                logger.info(
                    "Zero-shot split=%s | dates=%d | batches=%d",
                    split_name,
                    len(date_map),
                    split_batch_counts.get(split_name, 0),
                )
            for target_date in sorted(date_map.keys()):
                descriptors = date_map[target_date]
                for offset in range(0, len(descriptors), int(batch_size)):
                    batch_descriptors = descriptors[offset : offset + int(batch_size)]
                    progress.set_postfix_str(
                        f"split={split_name} date={pd.Timestamp(target_date).date()} n={len(batch_descriptors)}"
                    )
                    clean_descriptors: list[WindowDescriptor] = []
                    df_list: list[pd.DataFrame] = []
                    x_ts_list: list[pd.Series] = []
                    y_ts_list: list[pd.Series] = []
                    for descriptor in batch_descriptors:
                        panel = series_map[descriptor.instrument].frame
                        context = panel.iloc[
                            descriptor.target_index
                            - int(lookback_window)
                            + 1 : descriptor.target_index + 1
                        ]
                        future = panel.iloc[
                            descriptor.target_index + 1 : descriptor.target_index
                            + 1
                            + int(pred_len)
                        ]

                        context_df = context[RAW_FEATURE_COLS].copy()
                        if context_df.isna().any(axis=None):
                            continue

                        clean_descriptors.append(descriptor)
                        df_list.append(context_df)
                        x_ts_list.append(pd.Series(pd.to_datetime(context["datetime"]).to_numpy()))
                        y_ts_list.append(pd.Series(pd.to_datetime(future["datetime"]).to_numpy()))

                    if not clean_descriptors:
                        progress.update(1)
                        continue

                    pred_frames = predictor.predict_batch(
                        df_list=df_list,
                        x_timestamp_list=x_ts_list,
                        y_timestamp_list=y_ts_list,
                        pred_len=int(pred_len),
                        T=float(temperature),
                        top_k=int(top_k),
                        top_p=float(top_p),
                        sample_count=int(sample_count),
                        verbose=bool(verbose),
                    )
                    rows.extend(
                        _prediction_rows_from_batch(
                            pred_frames=pred_frames,
                            descriptors=clean_descriptors,
                            series_map=series_map,
                            split_name=split_name,
                            horizons=resolved_horizons,
                            model_name=model_name,
                            run_id=run_id,
                        )
                    )
                    progress.update(1)

            frame = pd.DataFrame(
                rows,
                columns=pd.Index(
                    [
                        "datetime",
                        "instrument",
                        "split",
                        "horizon",
                        "pred",
                        "target",
                        "model_name",
                        "run_id",
                    ]
                ),
            )
            out_frames[split_name] = frame
            if logger is not None:
                logger.info(
                    "Zero-shot split=%s completed with %d prediction rows.", split_name, len(frame)
                )
        return out_frames
    finally:
        progress.close()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)


def _resolve_model_and_tokenizer_paths(
    *,
    model_path: str | None,
    tokenizer_path: str | None,
    models_root: str,
    model_size: str,
) -> tuple[Path, Path]:
    if model_path and tokenizer_path:
        return Path(tokenizer_path).resolve(), Path(model_path).resolve()
    if model_path or tokenizer_path:
        raise ValueError("--model-path and --tokenizer-path must be provided together.")
    return resolve_local_kronos_paths(models_root=models_root, model_size=model_size)


def run_zero_shot_pipeline(config: KronosZeroShotPipelineConfig) -> dict[str, Any]:
    """Run the end-to-end Kronos zero-shot workflow and return its summary."""
    config_path = Path(config.config_path).resolve()
    resolved_config = resolve_config(config_path)
    split_names = list(config.split_names)
    horizon_values = list(config.horizon_values)
    lookback_window = int(
        config.lookback_window
        if config.lookback_window is not None
        else resolved_config.get("dataset", {}).get("lookback", 40)
    )
    pred_len = int(config.pred_len if config.pred_len is not None else (1 + max(horizon_values)))
    device = resolve_runtime_device(config.device)

    tokenizer_path, model_path = _resolve_model_and_tokenizer_paths(
        model_path=config.model_path,
        tokenizer_path=config.tokenizer_path,
        models_root=config.models_root,
        model_size=config.model_size,
    )

    feature_panel_path = (
        Path(config.feature_panel).resolve()
        if config.feature_panel
        else Path(resolve_feature_panel_path_from_config(config_path)).resolve()
    )
    feature_panel_df = load_feature_panel(feature_panel_path)

    experiment_name = config.experiment_name or str(resolved_config["experiment"]["name"])
    run_name = config.run_name or f"kronos_{config.model_size}_zero_shot"
    ctx = build_eval_context(
        config_path=config_path,
        experiment_name=experiment_name,
        root_dir=config.artifact_root,
        run_name=run_name,
        feature_panel_path=feature_panel_path,
        prediction_splits=split_names,
        layered_backtest=True,
    )
    ctx.logger.info("Run directory: %s", ctx.paths.run_dir)
    ctx.logger.info(
        "Using device=%s | model=%s | tokenizer=%s",
        device,
        model_path,
        tokenizer_path,
    )
    ctx.logger.info(
        "Zero-shot settings | lookback=%d pred_len=%d splits=%s horizons=%s",
        lookback_window,
        pred_len,
        split_names,
        horizon_values,
    )

    prediction_frames = generate_zero_shot_prediction_frames(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        feature_panel_df=feature_panel_df,
        split_names=split_names,
        lookback_window=lookback_window,
        pred_len=pred_len,
        horizons=horizon_values,
        sample_count=config.sample_count,
        temperature=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
        batch_size=config.batch_size,
        max_context=config.max_context,
        device=device,
        model_name=f"kronos_{config.model_size}_zero_shot",
        run_id=ctx.run_id,
        max_dates_per_split=config.max_dates_per_split,
        max_instruments_per_date=config.max_instruments_per_date,
        verbose=config.verbose,
        show_progress=config.show_progress,
        logger=ctx.logger,
    )

    row_counts = {split: int(len(frame)) for split, frame in prediction_frames.items()}
    empty_splits = [split for split, count in row_counts.items() if count <= 0]
    if empty_splits:
        raise ValueError(
            "Zero-shot inference produced no prediction rows for splits: "
            f"{empty_splits}. Check lookback/pred_len or split coverage."
        )

    prediction_paths, eval_summary = run_eval_from_prediction_frames(
        ctx=ctx,
        prediction_frames=prediction_frames,
    )
    result = ZeroShotResult(
        run_dir=str(ctx.paths.run_dir),
        prediction_paths=prediction_paths,
        eval_summary=eval_summary,
    )

    summary = {
        "mode": "zero_shot",
        "run_dir": result.run_dir,
        "config_path": str(config_path),
        "artifact_root": str(Path(config.artifact_root).resolve()),
        "feature_panel_path": str(feature_panel_path),
        "model_size": config.model_size,
        "model_path": str(model_path),
        "tokenizer_path": str(tokenizer_path),
        "device": device,
        "lookback_window": lookback_window,
        "pred_len": pred_len,
        "splits": split_names,
        "horizons": horizon_values,
        "sample_count": int(config.sample_count),
        "temperature": float(config.temperature),
        "top_k": int(config.top_k),
        "top_p": float(config.top_p),
        "prediction_row_counts": row_counts,
        "prediction_paths": result.prediction_paths,
        "eval_summary": result.eval_summary,
    }
    _write_json(ctx.paths.manifests_dir / "kronos_zero_shot_summary.json", summary)
    return summary


def run_finetune_pipeline(config: KronosFinetunePipelineConfig) -> dict[str, Any]:
    """Run the end-to-end Kronos finetune workflow and return its summary."""
    config_path = Path(config.config_path).resolve()
    resolved_config = resolve_config(config_path)
    split_names = list(config.split_names)
    horizon_values = list(config.horizon_values)
    lookback_window = int(
        config.lookback_window
        if config.lookback_window is not None
        else resolved_config.get("dataset", {}).get("lookback", 40)
    )
    pred_len = int(config.pred_len if config.pred_len is not None else (1 + max(horizon_values)))
    device = resolve_runtime_device(config.device)

    tokenizer_path, model_path = _resolve_model_and_tokenizer_paths(
        model_path=config.model_path,
        tokenizer_path=config.tokenizer_path,
        models_root=config.models_root,
        model_size=config.model_size,
    )

    feature_panel_path = (
        Path(config.feature_panel).resolve()
        if config.feature_panel
        else Path(resolve_feature_panel_path_from_config(config_path)).resolve()
    )
    feature_panel_df = load_feature_panel(feature_panel_path)

    experiment_name = config.experiment_name or str(resolved_config["experiment"]["name"])
    run_name = config.run_name or f"kronos_{config.model_size}_{config.init_mode}_finetune"
    ctx = build_eval_context(
        config_path=config_path,
        experiment_name=experiment_name,
        root_dir=config.artifact_root,
        run_name=run_name,
        feature_panel_path=feature_panel_path,
        prediction_splits=split_names,
        layered_backtest=True,
    )
    ctx.logger.info("Run directory: %s", ctx.paths.run_dir)
    ctx.logger.info(
        "Finetune settings | device=%s model=%s tokenizer=%s init_mode=%s",
        device,
        model_path,
        tokenizer_path,
        config.init_mode,
    )
    ctx.logger.info(
        "Dataset settings | lookback=%d pred_len=%d train_cap=%s val_cap=%s",
        lookback_window,
        pred_len,
        config.max_train_windows,
        config.max_val_windows,
    )

    modules = load_kronos_runtime_modules()
    use_pretrained = config.init_mode == "pretrained"

    tokenizer_output_dir = ctx.paths.checkpoints_dir / f"tokenizer_{config.init_mode}_ft"
    predictor_output_dir = ctx.paths.checkpoints_dir / f"predictor_{config.init_mode}_ft"

    tokenizer_summary = train_kronos_tokenizer_on_feature_panel(
        modules=modules,
        feature_panel_df=feature_panel_df,
        tokenizer_path=tokenizer_path,
        output_dir=tokenizer_output_dir,
        lookback_window=lookback_window,
        predict_window=pred_len,
        batch_size=config.batch_size,
        epochs=config.tokenizer_epochs,
        learning_rate=config.tokenizer_lr,
        weight_decay=config.weight_decay,
        clip=config.clip,
        seed=config.seed,
        device=device,
        max_train_windows=config.max_train_windows,
        max_val_windows=config.max_val_windows,
        use_pretrained=use_pretrained,
        logger=ctx.logger,
        show_progress=config.show_progress,
    )
    predictor_summary = train_kronos_predictor_on_feature_panel(
        modules=modules,
        feature_panel_df=feature_panel_df,
        tokenizer_model_path=tokenizer_output_dir,
        predictor_path=model_path,
        output_dir=predictor_output_dir,
        lookback_window=lookback_window,
        predict_window=pred_len,
        batch_size=config.batch_size,
        epochs=config.predictor_epochs,
        learning_rate=config.predictor_lr,
        weight_decay=config.weight_decay,
        clip=config.clip,
        seed=config.seed,
        device=device,
        max_train_windows=config.max_train_windows,
        max_val_windows=config.max_val_windows,
        use_pretrained_predictor=use_pretrained,
        logger=ctx.logger,
        show_progress=config.show_progress,
    )

    prediction_frames = generate_zero_shot_prediction_frames(
        model_path=predictor_output_dir,
        tokenizer_path=tokenizer_output_dir,
        feature_panel_df=feature_panel_df,
        split_names=split_names,
        lookback_window=lookback_window,
        pred_len=pred_len,
        horizons=horizon_values,
        sample_count=config.sample_count,
        temperature=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
        batch_size=config.batch_size,
        max_context=config.max_context,
        device=device,
        model_name=f"kronos_{config.model_size}_{config.init_mode}_finetune",
        run_id=ctx.run_id,
        max_dates_per_split=config.max_dates_per_split,
        max_instruments_per_date=config.max_instruments_per_date,
        verbose=config.verbose,
        show_progress=config.show_progress,
        logger=ctx.logger,
    )

    row_counts = {split: int(len(frame)) for split, frame in prediction_frames.items()}
    empty_splits = [split for split, count in row_counts.items() if count <= 0]
    if empty_splits:
        raise ValueError(
            "Finetuned inference produced no prediction rows for splits: "
            f"{empty_splits}. Check lookback/pred_len or split coverage."
        )

    prediction_paths, eval_summary = run_eval_from_prediction_frames(
        ctx=ctx,
        prediction_frames=prediction_frames,
    )
    result = FinetuneResult(
        run_dir=str(ctx.paths.run_dir),
        tokenizer_path=str(tokenizer_output_dir),
        predictor_path=str(predictor_output_dir),
        train_summary={
            "tokenizer": tokenizer_summary,
            "predictor": predictor_summary,
        },
        prediction_paths=prediction_paths,
        eval_summary=eval_summary,
    )

    summary = {
        "mode": "finetune",
        "run_dir": result.run_dir,
        "config_path": str(config_path),
        "artifact_root": str(Path(config.artifact_root).resolve()),
        "feature_panel_path": str(feature_panel_path),
        "model_size": config.model_size,
        "init_mode": config.init_mode,
        "base_model_path": str(model_path),
        "base_tokenizer_path": str(tokenizer_path),
        "finetuned_model_path": result.predictor_path,
        "finetuned_tokenizer_path": result.tokenizer_path,
        "device": device,
        "lookback_window": lookback_window,
        "pred_len": pred_len,
        "splits": split_names,
        "horizons": horizon_values,
        "clip": float(config.clip),
        "seed": int(config.seed),
        "prediction_row_counts": row_counts,
        "prediction_paths": result.prediction_paths,
        "tokenizer_train_summary": tokenizer_summary,
        "predictor_train_summary": predictor_summary,
        "eval_summary": result.eval_summary,
    }
    _write_json(ctx.paths.manifests_dir / "kronos_finetune_summary.json", summary)
    return summary


def run_kronos_train_pipeline(
    ctx: RunContext,
    resolved_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Kronos through the standard model-bench train-stage dispatch."""
    resolved_config = resolved_config or ctx.config
    train_cfg = resolved_config.get("train", {})
    kronos_cfg = train_cfg.get("kronos", {}) or {}
    mode = str(kronos_cfg.get("mode", "zero_shot")).strip().lower()

    split_names = [str(split) for split in kronos_cfg.get("prediction_splits", ["valid", "test"])]
    horizon_values = [int(horizon) for horizon in kronos_cfg.get("horizons", [1, 5, 10])]
    lookback_window = _as_int(
        kronos_cfg.get("lookback_window")
        if kronos_cfg.get("lookback_window") is not None
        else resolved_config.get("dataset", {}).get("lookback", 40)
    )
    pred_len = _as_int(
        kronos_cfg.get("pred_len")
        if kronos_cfg.get("pred_len") is not None
        else (1 + max(horizon_values))
    )
    runtime_cfg = resolved_config.get("runtime", {})
    device = resolve_runtime_device(str(runtime_cfg.get("device", "auto")))

    tokenizer_path, model_path = _resolve_model_and_tokenizer_paths(
        model_path=kronos_cfg.get("model_path"),
        tokenizer_path=kronos_cfg.get("tokenizer_path"),
        models_root=str(kronos_cfg.get("models_root")),
        model_size=str(kronos_cfg.get("model_size", "small")),
    )

    feature_panel_ref = kronos_cfg.get("feature_panel_path") or resolved_config.get(
        "outputs", {}
    ).get("feature_panel_path")
    if not feature_panel_ref:
        raise ValueError("Kronos train pipeline requires outputs.feature_panel_path.")
    feature_panel_path = Path(str(feature_panel_ref)).resolve()
    feature_panel_df = load_feature_panel(feature_panel_path)

    ctx.logger.info("Kronos backend active | mode=%s | device=%s", mode, device)
    ctx.logger.info("Kronos model=%s | tokenizer=%s", model_path, tokenizer_path)
    ctx.logger.info(
        "Kronos data settings | lookback=%d pred_len=%d splits=%s horizons=%s",
        lookback_window,
        pred_len,
        split_names,
        horizon_values,
    )

    if mode == "zero_shot":
        prediction_frames = generate_zero_shot_prediction_frames(
            model_path=model_path,
            tokenizer_path=tokenizer_path,
            feature_panel_df=feature_panel_df,
            split_names=split_names,
            lookback_window=lookback_window,
            pred_len=pred_len,
            horizons=horizon_values,
            sample_count=int(kronos_cfg.get("sample_count", 1)),
            temperature=float(kronos_cfg.get("temperature", 1.0)),
            top_k=int(kronos_cfg.get("top_k", 0)),
            top_p=float(kronos_cfg.get("top_p", 0.9)),
            batch_size=int(kronos_cfg.get("batch_size", 32)),
            max_context=kronos_cfg.get("max_context"),
            device=device,
            model_name=f"kronos_{kronos_cfg.get('model_size', 'small')}_zero_shot",
            run_id=ctx.run_id,
            max_dates_per_split=kronos_cfg.get("max_dates_per_split"),
            max_instruments_per_date=kronos_cfg.get("max_instruments_per_date"),
            verbose=bool(kronos_cfg.get("verbose", False)),
            show_progress=bool(kronos_cfg.get("show_progress", True)),
            logger=ctx.logger,
        )
        tokenizer_summary = None
        predictor_summary = None
        finetuned_model_path = None
        finetuned_tokenizer_path = None
    else:
        modules = load_kronos_runtime_modules()
        init_mode = str(kronos_cfg.get("init_mode", "pretrained")).strip().lower()
        use_pretrained = init_mode == "pretrained"

        tokenizer_output_dir = ctx.paths.checkpoints_dir / f"tokenizer_{init_mode}_ft"
        predictor_output_dir = ctx.paths.checkpoints_dir / f"predictor_{init_mode}_ft"

        tokenizer_summary = train_kronos_tokenizer_on_feature_panel(
            modules=modules,
            feature_panel_df=feature_panel_df,
            tokenizer_path=tokenizer_path,
            output_dir=tokenizer_output_dir,
            lookback_window=lookback_window,
            predict_window=pred_len,
            batch_size=int(kronos_cfg.get("batch_size", 16)),
            epochs=int(kronos_cfg.get("tokenizer_epochs", 3)),
            learning_rate=float(kronos_cfg.get("tokenizer_lr", 2.0e-4)),
            weight_decay=float(kronos_cfg.get("weight_decay", 1.0e-4)),
            clip=float(kronos_cfg.get("clip", 5.0)),
            seed=_as_int(kronos_cfg.get("seed", runtime_cfg.get("seed", 42))),
            device=device,
            max_train_windows=kronos_cfg.get("max_train_windows"),
            max_val_windows=kronos_cfg.get("max_val_windows"),
            use_pretrained=use_pretrained,
            logger=ctx.logger,
            show_progress=bool(kronos_cfg.get("show_progress", True)),
        )
        predictor_summary = train_kronos_predictor_on_feature_panel(
            modules=modules,
            feature_panel_df=feature_panel_df,
            tokenizer_model_path=tokenizer_output_dir,
            predictor_path=model_path,
            output_dir=predictor_output_dir,
            lookback_window=lookback_window,
            predict_window=pred_len,
            batch_size=int(kronos_cfg.get("batch_size", 16)),
            epochs=int(kronos_cfg.get("predictor_epochs", 3)),
            learning_rate=float(kronos_cfg.get("predictor_lr", 2.0e-4)),
            weight_decay=float(kronos_cfg.get("weight_decay", 1.0e-4)),
            clip=float(kronos_cfg.get("clip", 5.0)),
            seed=_as_int(kronos_cfg.get("seed", runtime_cfg.get("seed", 42))),
            device=device,
            max_train_windows=kronos_cfg.get("max_train_windows"),
            max_val_windows=kronos_cfg.get("max_val_windows"),
            use_pretrained_predictor=use_pretrained,
            logger=ctx.logger,
            show_progress=bool(kronos_cfg.get("show_progress", True)),
        )

        prediction_frames = generate_zero_shot_prediction_frames(
            model_path=predictor_output_dir,
            tokenizer_path=tokenizer_output_dir,
            feature_panel_df=feature_panel_df,
            split_names=split_names,
            lookback_window=lookback_window,
            pred_len=pred_len,
            horizons=horizon_values,
            sample_count=int(kronos_cfg.get("sample_count", 1)),
            temperature=float(kronos_cfg.get("temperature", 1.0)),
            top_k=int(kronos_cfg.get("top_k", 0)),
            top_p=float(kronos_cfg.get("top_p", 0.9)),
            batch_size=int(kronos_cfg.get("batch_size", 16)),
            max_context=kronos_cfg.get("max_context"),
            device=device,
            model_name=f"kronos_{kronos_cfg.get('model_size', 'small')}_{init_mode}_finetune",
            run_id=ctx.run_id,
            max_dates_per_split=kronos_cfg.get("max_dates_per_split"),
            max_instruments_per_date=kronos_cfg.get("max_instruments_per_date"),
            verbose=bool(kronos_cfg.get("verbose", False)),
            show_progress=bool(kronos_cfg.get("show_progress", True)),
            logger=ctx.logger,
        )
        finetuned_model_path = str(predictor_output_dir)
        finetuned_tokenizer_path = str(tokenizer_output_dir)

    row_counts = {split: int(len(frame)) for split, frame in prediction_frames.items()}
    empty_splits = [split for split, count in row_counts.items() if count <= 0]
    if empty_splits:
        raise ValueError(
            "Kronos train pipeline produced no prediction rows for splits: "
            f"{empty_splits}. Check lookback/pred_len or split coverage."
        )

    prediction_paths = save_prediction_frames_to_ctx(ctx=ctx, prediction_frames=prediction_frames)
    summary = {
        "stage": "train",
        "status": "completed",
        "backend": "kronos",
        "mode": mode,
        "model_size": str(kronos_cfg.get("model_size", "small")),
        "device": device,
        "feature_panel_path": str(feature_panel_path),
        "base_model_path": str(model_path),
        "base_tokenizer_path": str(tokenizer_path),
        "finetuned_model_path": finetuned_model_path,
        "finetuned_tokenizer_path": finetuned_tokenizer_path,
        "lookback_window": lookback_window,
        "pred_len": pred_len,
        "splits": split_names,
        "horizons": horizon_values,
        "prediction_row_counts": row_counts,
        "prediction_paths": prediction_paths,
        "tokenizer_train_summary": tokenizer_summary,
        "predictor_train_summary": predictor_summary,
    }
    save_metrics(summary, str(ctx.paths.manifests_dir / "train_stage_summary.json"))
    if mode == "zero_shot":
        save_metrics(summary, str(ctx.paths.manifests_dir / "kronos_zero_shot_summary.json"))
    else:
        save_metrics(summary, str(ctx.paths.manifests_dir / "kronos_finetune_summary.json"))
    ctx.logger.info("Kronos train stage completed with splits: %s", split_names)
    return summary


__all__ = [
    "KronosFinetunePipelineConfig",
    "KronosZeroShotPipelineConfig",
    "build_eval_context",
    "generate_zero_shot_prediction_frames",
    "parse_csv_ints",
    "parse_csv_strings",
    "resolve_runtime_device",
    "run_eval_from_prediction_frames",
    "run_kronos_train_pipeline",
    "run_finetune_pipeline",
    "run_zero_shot_pipeline",
]
