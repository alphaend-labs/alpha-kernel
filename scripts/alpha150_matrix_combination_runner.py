"""Shared orchestration for Alpha150 matrix-based combination experiments."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Generic, TypeVar

import pandas as pd
from alpha150_neutralization import (
    apply_configured_neutralization,
    validate_neutralization_configuration,
    write_neutralization_artifacts,
)
from run_alpha150_equal_weight_portfolio import (
    _json_default,
    _read_benchmark_panel,
    _read_execution_panel,
    build_alphaloop_calculator,
    compute_factor_metrics,
    iter_components,
    load_alpha150_factors,
    prepare_versioned_cache_dir,
    run_factor_portfolio_backtest,
    validate_cache_files,
)

from factor_kernel.factors import FactorMatrix, build_factor_matrix
from model_bench.core.config import resolve_config

Selection = TypeVar("Selection")


@dataclass(frozen=True)
class MatrixCombinationStrategy(Generic[Selection]):
    """Model-specific hooks around the shared matrix experiment lifecycle."""

    method: str
    metrics_key: str
    fit: Callable[..., tuple[pd.DataFrame, Selection]]
    model_payload: Callable[[Selection], dict[str, Any]]
    metrics_payload: Callable[[Selection], dict[str, Any]]
    write_artifacts: Callable[[Path, FactorMatrix, Selection, dict[str, Any]], None]
    validate_configuration: Callable[[dict[str, Any]], None]


def run_matrix_based_combination(
    args: Any,
    *,
    strategy: MatrixCombinationStrategy[Selection],
) -> Path:
    """Run the shared config/cache/matrix/backtest/artifact lifecycle."""
    config = resolve_config(args.config)
    validate_neutralization_configuration(
        dict(config["factor_combination"]), getattr(args, "exposure_panel", None)
    )
    factors = load_alpha150_factors(args.alpha150_json, max_factors=args.max_factors)
    data_cfg = dict(config["data"])
    combination_cfg = dict(config["factor_combination"])
    backtest_cfg = dict(config["backtest"])
    configured_method = str(combination_cfg.get("method", "")).strip().lower()
    if configured_method != strategy.method:
        raise ValueError(
            f"The {strategy.method} runner requires factor_combination.method={strategy.method!r}."
        )
    strategy.validate_configuration(combination_cfg)

    if args.provider_uri is not None:
        benchmark_cfg = dict(backtest_cfg.get("benchmark", {}))
        benchmark_cfg["provider_uri"] = str(args.provider_uri)
        backtest_cfg["benchmark"] = benchmark_cfg

    provider_uri = Path(str(backtest_cfg["benchmark"]["provider_uri"]))
    execution_end = str(data_cfg["execution_end_date"])
    if args.compute_missing and args.alphaloop_root is None:
        raise ValueError("--alphaloop-root is required with --compute-missing.")
    cache_dir = prepare_versioned_cache_dir(
        args.cache_dir,
        provider_uri=provider_uri,
        warmup_start=str(args.warmup_start),
        execution_end_date=execution_end,
        create=bool(args.compute_missing),
    )
    calculator = None
    if args.compute_missing:
        calculator = build_alphaloop_calculator(
            args.alphaloop_root,
            cache_dir,
            provider_uri=provider_uri,
            warmup_start=str(args.warmup_start),
            execution_end_date=execution_end,
        )
    else:
        validate_cache_files(factors, cache_dir)

    matrix_start = str(data_cfg["matrix_start_date"])
    prediction_start = str(data_cfg["start_date"])
    prediction_end = str(data_cfg["end_date"])
    training_cfg = dict(combination_cfg.get("training", {}))
    target_col = str(training_cfg["target_col"])
    full_execution = _read_execution_panel(
        args.execution_panel,
        start_date=matrix_start,
        execution_end_date=execution_end,
        target_cols=target_col,
    )
    matrix_universe = full_execution[full_execution["datetime"] <= pd.Timestamp(prediction_end)][
        ["datetime", "instrument"]
    ].copy()
    matrix = build_factor_matrix(
        iter_components(factors, cache_dir, calculator=calculator),
        matrix_universe,
        full_execution[["datetime", "instrument", target_col]],
        target_col=target_col,
        normalization=str(combination_cfg["normalization"]),
        target_transform=str(training_cfg.get("target_transform", "qlib_cs_rank")),
    )
    combined_panel, selection = strategy.fit(
        matrix,
        combination_cfg=combination_cfg,
        backtest_cfg=backtest_cfg,
        prediction_start=prediction_start,
        prediction_end=prediction_end,
    )

    execution = full_execution[full_execution["datetime"] >= pd.Timestamp(prediction_start)].copy()
    applied_neutralization = apply_configured_neutralization(
        combined_panel,
        combination_cfg=combination_cfg,
        exposure_panel_path=getattr(args, "exposure_panel", None),
        label_panel=execution[["datetime", "instrument", target_col]],
        target_col=target_col,
    )
    benchmark = _read_benchmark_panel(
        backtest_cfg,
        start_date=prediction_start,
        execution_end_date=execution_end,
    )
    portfolio = run_factor_portfolio_backtest(
        applied_neutralization.panel,
        execution,
        backtest_cfg,
        benchmark_panel_df=benchmark,
        preprocess=None,
        model_name=str(combination_cfg["composite_name"]),
        run_id=str(combination_cfg["composite_id"]),
        metric_names=list(config.get("metrics", {}).get("portfolio", [])) or None,
        target_col=target_col,
    )
    factor_metrics, rankic = compute_factor_metrics(portfolio.prediction_df, horizons=["1d"])

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = args.output_root or Path(str(config["artifacts"]["root_dir"]))
    run_name = args.run_name or str(config["experiment"]["name"])
    run_dir = root / run_name / timestamp
    for child in ["data", "models", "predictions", "metrics", "portfolio", "manifests"]:
        (run_dir / child).mkdir(parents=True, exist_ok=True)

    applied_neutralization.panel.to_parquet(
        run_dir / "data" / "combined_factor.parquet", index=False
    )
    write_neutralization_artifacts(run_dir, applied_neutralization)
    portfolio.prediction_df.to_parquet(
        run_dir / "predictions" / "test_predictions.parquet", index=False
    )
    rankic.to_parquet(run_dir / "metrics" / "rankic_daily.parquet", index=False)
    backtest_result = portfolio.backtest_result
    for name in ["portfolio_curve", "target_weights", "orders", "fills", "holdings", "account"]:
        getattr(backtest_result, name).to_parquet(
            run_dir / "portfolio" / f"{name}.parquet", index=False
        )

    resolved_model_payload = strategy.model_payload(selection)
    strategy.write_artifacts(run_dir, matrix, selection, resolved_model_payload)
    metrics = {
        "factor": factor_metrics,
        "portfolio": backtest_result.metrics,
        "diagnostics": backtest_result.diagnostics,
        strategy.metrics_key: strategy.metrics_payload(selection),
    }
    if applied_neutralization.enabled:
        metrics["neutralization"] = applied_neutralization.metrics_payload()
    _write_json(run_dir / "metrics" / "metrics.json", metrics)
    manifest = {
        "experiment": run_name,
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": str(args.config.resolve()),
        "alpha150_json": str(args.alpha150_json.resolve()),
        "cache_dir": str(cache_dir.resolve()),
        "execution_panel": str(args.execution_panel.resolve()),
        "neutralization": applied_neutralization.manifest_payload(),
        "period": {
            "matrix_start_date": matrix_start,
            "prediction_start": prediction_start,
            "prediction_end": prediction_end,
            "execution_end_date": execution_end,
        },
        "matrix": {
            "rows": len(matrix.keys),
            "factors": len(matrix.factor_ids),
            "target_col": matrix.target_col,
            "target_transform": matrix.target_transform,
        },
        "model": resolved_model_payload,
        "backtest": backtest_cfg,
    }
    _write_json(run_dir / "manifests" / "run_manifest.json", manifest)
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=_json_default))
    print(f"Run directory: {run_dir}")
    return run_dir


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


__all__ = ["MatrixCombinationStrategy", "run_matrix_based_combination"]
