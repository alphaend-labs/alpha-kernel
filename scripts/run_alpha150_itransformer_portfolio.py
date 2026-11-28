#!/usr/bin/env python3
"""Train and backtest a leakage-safe Alpha150 iTransformer combination."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from alpha150_neutralization import (
    apply_configured_neutralization,
    validate_neutralization_configuration,
    write_neutralization_artifacts,
)

ROOT = Path(__file__).resolve().parents[1]
FACTOR_KERNEL_SRC = ROOT / "packages" / "factor-kernel" / "src"
if str(FACTOR_KERNEL_SRC) not in sys.path:
    sys.path.insert(0, str(FACTOR_KERNEL_SRC))

from run_alpha150_equal_weight_portfolio import (  # noqa: E402
    CACHE_MANIFEST_NAME,
    _json_default,
    _parse_horizon_days,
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

from factor_kernel.factors import build_factor_matrix  # noqa: E402
from model_bench.core.config import compute_config_digest  # noqa: E402
from model_bench.core.context import build_run_context  # noqa: E402
from model_bench.data.alpha150_transformer import (  # noqa: E402
    build_alpha150_transformer_dataset,
    save_uncompressed_window_dataset,
)
from model_bench.training.config import (  # noqa: E402
    resolve_train_defaults,
    validate_train_config,
)
from model_bench.training.pipeline import run_train_pipeline  # noqa: E402
from model_bench.training.refit import run_fixed_epoch_refit  # noqa: E402

DEFAULT_CONFIG = (
    ROOT
    / "packages"
    / "model-bench"
    / "configs"
    / "factors"
    / "alpha150_itransformer_portfolio.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--alpha150-json", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--execution-panel", type=Path, required=True)
    parser.add_argument(
        "--exposure-panel",
        type=Path,
        help="Point-in-time exposure panel required when neutralization is enabled.",
    )
    parser.add_argument("--provider-uri", type=Path)
    parser.add_argument("--compute-missing", action="store_true")
    parser.add_argument("--alphaloop-root", type=Path)
    parser.add_argument("--warmup-start", default="2016-01-01")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--max-factors", type=int)
    parser.add_argument("--device")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument(
        "--rebuild-dataset",
        action="store_true",
        help="Atomically replace an existing dataset after its contract is checked.",
    )
    return parser.parse_args()


def validate_experiment_contract(config: dict[str, Any]) -> None:
    combination = dict(config.get("factor_combination", {}))
    training = dict(combination.get("training", {}))
    backtest = dict(config.get("backtest", {}))
    if str(combination.get("method", "")).strip().lower() != "itransformer":
        raise ValueError("The runner requires factor_combination.method='itransformer'.")
    if str(combination.get("missing_policy", "")).strip().lower() != "neutral":
        raise ValueError("The iTransformer baseline requires missing_policy='neutral'.")
    purge_dates = int(training.get("purge_dates", 0))
    trade_delay = int(backtest.get("execution", {}).get("trade_delay", 1))
    horizon_days = _parse_horizon_days(str(backtest.get("horizon", "1d")))
    minimum_safe_purge = trade_delay + horizon_days
    if purge_dates < minimum_safe_purge:
        raise ValueError(
            "iTransformer purge_dates would expose unrealized labels: "
            f"configured={purge_dates}, required>={minimum_safe_purge}."
        )
    split = dict(config.get("dataset", {}).get("split", {}))
    required_split = [
        "train_start",
        "train_end",
        "valid_start",
        "valid_end",
        "test_start",
        "test_end",
    ]
    missing = [key for key in required_split if not split.get(key)]
    if missing:
        raise ValueError(f"Missing dataset split fields: {missing}")
    if pd.Timestamp(split["valid_end"]) >= pd.Timestamp(split["test_start"]):
        raise ValueError("Validation must end before the test period starts.")


def build_dataset_request(
    *,
    config: dict[str, Any],
    factors: list[dict[str, str]],
    cache_dir: Path,
    alpha150_json: Path,
    execution_panel: Path,
) -> dict[str, Any]:
    dataset_cfg = dict(config["dataset"])
    combination = dict(config["factor_combination"])
    training = dict(combination["training"])
    return {
        "schema_version": "alpha150_itransformer_dataset_request_v1",
        "alpha150_json": str(alpha150_json.resolve()),
        "execution_panel": str(execution_panel.resolve()),
        "cache_dir": str(cache_dir.resolve()),
        "factor_contract": [
            {
                "factor_id": str(factor["factor_id"]),
                "expression": str(factor["expression"]),
            }
            for factor in factors
        ],
        "matrix_start_date": str(config["data"]["matrix_start_date"]),
        "execution_end_date": str(config["data"]["execution_end_date"]),
        "lookback": int(dataset_cfg["lookback"]),
        "split": dict(dataset_cfg["split"]),
        "normalization": str(combination["normalization"]),
        "missing_policy": str(combination["missing_policy"]),
        "min_available_components": int(combination["min_available_components"]),
        "target_col": str(training["target_col"]),
        "target_transform": str(training["target_transform"]),
        "purge_dates": int(training["purge_dates"]),
        "min_factor_coverage": float(training["min_factor_coverage"]),
    }


def prepare_training_dataset(
    *,
    config: dict[str, Any],
    factors: list[dict[str, str]],
    cache_dir: Path,
    calculator: Any | None,
    execution_panel_path: Path,
    alpha150_json: Path,
    rebuild: bool,
) -> tuple[Path, dict[str, Any]]:
    """Build or contract-check the reusable full Alpha150 window dataset."""
    dataset_path = Path(str(config["outputs"]["dataset_path"]))
    manifest_path = dataset_path.with_suffix(".manifest.json")
    request = build_dataset_request(
        config=config,
        factors=factors,
        cache_dir=cache_dir,
        alpha150_json=alpha150_json,
        execution_panel=execution_panel_path,
    )
    if dataset_path.is_file() and manifest_path.is_file() and not rebuild:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("request") != request:
            raise ValueError(
                "Existing iTransformer dataset contract differs from this run. "
                "Use a different --dataset-path or pass --rebuild-dataset."
            )
        return dataset_path, manifest
    if (dataset_path.exists() or manifest_path.exists()) and not rebuild:
        raise ValueError(
            "The dataset and manifest must either both exist or both be absent. "
            "Pass --rebuild-dataset to replace the incomplete artifact."
        )

    data_cfg = dict(config["data"])
    combination = dict(config["factor_combination"])
    training = dict(combination["training"])
    dataset_cfg = dict(config["dataset"])
    split = dict(dataset_cfg["split"])
    full_execution = _read_execution_panel(
        execution_panel_path,
        start_date=str(data_cfg["matrix_start_date"]),
        execution_end_date=str(data_cfg["execution_end_date"]),
        target_cols=str(training["target_col"]),
    )
    matrix_universe = full_execution[full_execution["datetime"] <= pd.Timestamp(split["test_end"])][
        ["datetime", "instrument"]
    ].copy()
    matrix = build_factor_matrix(
        iter_components(factors, cache_dir, calculator=calculator),
        matrix_universe,
        full_execution[["datetime", "instrument", str(training["target_col"])]],
        target_col=str(training["target_col"]),
        normalization=str(combination["normalization"]),
        target_transform=str(training["target_transform"]),
    )
    built = build_alpha150_transformer_dataset(
        matrix,
        lookback=int(dataset_cfg["lookback"]),
        train_start=str(split["train_start"]),
        train_end=str(split["train_end"]),
        valid_start=str(split["valid_start"]),
        valid_end=str(split["valid_end"]),
        test_start=str(split["test_start"]),
        test_end=str(split["test_end"]),
        purge_dates=int(training["purge_dates"]),
        min_factor_coverage=float(training["min_factor_coverage"]),
        min_available_components=int(combination["min_available_components"]),
        missing_policy=str(combination["missing_policy"]),
    )
    save_uncompressed_window_dataset(built.dataset, dataset_path)
    split_values, split_counts = np.unique(built.dataset["split"], return_counts=True)
    manifest = {
        "schema_version": "alpha150_itransformer_dataset_manifest_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "request": request,
        "contract": built.contract,
        "shape": {
            "X": list(built.dataset["X"].shape),
            "y": list(built.dataset["y"].shape),
        },
        "split_rows": {
            str(name): int(count) for name, count in zip(split_values, split_counts, strict=True)
        },
    }
    _write_json_atomic(manifest_path, manifest)
    return dataset_path, manifest


def prediction_to_factor_panel(
    prediction: pd.DataFrame,
    *,
    composite_id: str,
    composite_name: str,
) -> pd.DataFrame:
    """Convert the standard test prediction frame into a single factor panel."""
    required = {"datetime", "instrument", "horizon", "pred"}
    missing = sorted(required - set(prediction.columns))
    if missing:
        raise ValueError(f"Transformer prediction frame is missing columns: {missing}")
    test = prediction[prediction["horizon"].astype(str) == "1d"].copy()
    if test.empty:
        raise ValueError("Transformer prediction frame has no 1d rows.")
    if test.duplicated(["datetime", "instrument"]).any():
        raise ValueError("Transformer predictions contain duplicate market keys.")
    panel = test[["datetime", "instrument"]].copy()
    panel["factor_id"] = str(composite_id)
    panel["factor_name"] = str(composite_name)
    panel["factor_value"] = pd.to_numeric(test["pred"], errors="coerce")
    return panel.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def run(args: argparse.Namespace) -> Path:
    from model_bench.core.config import resolve_config

    config = resolve_train_defaults(resolve_config(args.config))
    if args.output_root is not None:
        config["artifacts"]["root_dir"] = str(args.output_root)
    if args.dataset_path is not None:
        config["outputs"]["dataset_path"] = str(args.dataset_path)
    if args.run_name is not None:
        config["artifacts"]["run_name"] = str(args.run_name)
    if args.device is not None:
        config["runtime"]["device"] = str(args.device)
    if args.max_epochs is not None:
        config["train"]["max_epochs"] = int(args.max_epochs)
    if args.num_workers is not None:
        config["train"]["num_workers"] = int(args.num_workers)
        if int(args.num_workers) == 0:
            config["train"]["persistent_workers"] = False
    validate_experiment_contract(config)
    validate_train_config(config)
    validate_neutralization_configuration(
        dict(config["factor_combination"]), getattr(args, "exposure_panel", None)
    )

    factors = load_alpha150_factors(args.alpha150_json, max_factors=args.max_factors)
    backtest_cfg = dict(config["backtest"])
    if args.provider_uri is not None:
        benchmark_cfg = dict(backtest_cfg.get("benchmark", {}))
        benchmark_cfg["provider_uri"] = str(args.provider_uri)
        backtest_cfg["benchmark"] = benchmark_cfg
        config["backtest"] = backtest_cfg
    provider_uri = Path(str(backtest_cfg["benchmark"]["provider_uri"]))
    if args.compute_missing and args.alphaloop_root is None:
        raise ValueError("--alphaloop-root is required with --compute-missing.")
    cache_dir = prepare_versioned_cache_dir(
        args.cache_dir,
        provider_uri=provider_uri,
        warmup_start=str(args.warmup_start),
        execution_end_date=str(config["data"]["execution_end_date"]),
        create=bool(args.compute_missing),
    )
    calculator = None
    if args.compute_missing:
        calculator = build_alphaloop_calculator(
            args.alphaloop_root,
            cache_dir,
            provider_uri=provider_uri,
            warmup_start=str(args.warmup_start),
            execution_end_date=str(config["data"]["execution_end_date"]),
        )
    else:
        validate_cache_files(factors, cache_dir)

    dataset_path, dataset_manifest = prepare_training_dataset(
        config=config,
        factors=factors,
        cache_dir=cache_dir,
        calculator=calculator,
        execution_panel_path=args.execution_panel,
        alpha150_json=args.alpha150_json,
        rebuild=bool(args.rebuild_dataset),
    )
    config["outputs"]["dataset_path"] = str(dataset_path)
    config["runtime"]["config_path"] = str(args.config.resolve())
    config["runtime"]["resolved_at"] = datetime.now(UTC).isoformat()
    config["runtime"]["config_digest"] = compute_config_digest(config)
    ctx = build_run_context(config)
    selection_summary = run_train_pipeline(ctx)
    best_epoch = int(selection_summary["best_epoch"])
    if best_epoch <= 0:
        raise RuntimeError("Validation selection did not produce a positive best epoch.")
    selection_test_path = ctx.paths.predictions_dir / "selection_test_predictions.parquet"
    generated_test_path = ctx.paths.predictions_dir / "test_predictions.parquet"
    if generated_test_path.is_file():
        generated_test_path.replace(selection_test_path)
        selection_summary["test_prediction_path"] = str(selection_test_path)
    refit_summary = run_fixed_epoch_refit(ctx, epochs=best_epoch)

    prediction = pd.read_parquet(ctx.paths.predictions_dir / "test_predictions.parquet")
    combination = dict(config["factor_combination"])
    combined_panel = prediction_to_factor_panel(
        prediction,
        composite_id=str(combination["composite_id"]),
        composite_name=str(combination["composite_name"]),
    )
    split = dict(config["dataset"]["split"])
    execution = _read_execution_panel(
        args.execution_panel,
        start_date=str(split["test_start"]),
        execution_end_date=str(config["data"]["execution_end_date"]),
        target_cols=str(combination["training"]["target_col"]),
    )
    applied_neutralization = apply_configured_neutralization(
        combined_panel,
        combination_cfg=combination,
        exposure_panel_path=getattr(args, "exposure_panel", None),
        label_panel=execution[
            ["datetime", "instrument", str(combination["training"]["target_col"])]
        ],
        target_col=str(combination["training"]["target_col"]),
    )
    benchmark = _read_benchmark_panel(
        backtest_cfg,
        start_date=str(split["test_start"]),
        execution_end_date=str(config["data"]["execution_end_date"]),
    )
    portfolio = run_factor_portfolio_backtest(
        applied_neutralization.panel,
        execution,
        backtest_cfg,
        benchmark_panel_df=benchmark,
        preprocess=None,
        model_name=str(combination["composite_name"]),
        run_id=ctx.run_id,
        metric_names=list(config.get("metrics", {}).get("portfolio", [])) or None,
        target_col=str(combination["training"]["target_col"]),
    )
    factor_metrics, rankic = compute_factor_metrics(portfolio.prediction_df, horizons=["1d"])

    data_dir = ctx.paths.run_dir / "data"
    portfolio_dir = ctx.paths.run_dir / "portfolio"
    data_dir.mkdir(parents=True, exist_ok=True)
    portfolio_dir.mkdir(parents=True, exist_ok=True)
    applied_neutralization.panel.to_parquet(data_dir / "combined_factor.parquet", index=False)
    write_neutralization_artifacts(ctx.paths.run_dir, applied_neutralization)
    rankic.to_parquet(ctx.paths.metrics_dir / "rankic_daily.parquet", index=False)
    result = portfolio.backtest_result
    for name in ["portfolio_curve", "target_weights", "orders", "fills", "holdings", "account"]:
        getattr(result, name).to_parquet(portfolio_dir / f"{name}.parquet", index=False)

    metrics = {
        "factor": factor_metrics,
        "portfolio": result.metrics,
        "diagnostics": result.diagnostics,
        "itransformer": {
            "best_epoch": best_epoch,
            "best_validation_metric": selection_summary["best_metric"],
            "final_refit_train_loss": refit_summary["final_train_loss"],
            "device": refit_summary["device"],
            "input_factor_count": len(dataset_manifest["contract"]["active_factor_ids"]),
            "missing_policy": combination["missing_policy"],
            "lookback": int(config["dataset"]["lookback"]),
        },
    }
    if applied_neutralization.enabled:
        metrics["neutralization"] = applied_neutralization.metrics_payload()
    _write_json_atomic(ctx.paths.metrics_dir / "metrics.json", metrics)
    model_contract = {
        "schema_version": "alpha150_itransformer_model_v1",
        "dataset_contract": dataset_manifest["contract"],
        "resolved_model_config": refit_summary["resolved_model_config"],
        "selected_epoch": best_epoch,
        "selection_checkpoint": selection_summary["best_checkpoint_path"],
        "final_checkpoint": refit_summary["checkpoint_path"],
    }
    _write_json_atomic(ctx.paths.checkpoints_dir / "model_contract.json", model_contract)
    run_manifest = {
        "experiment": config["experiment"]["name"],
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": str(args.config.resolve()),
        "alpha150_json": str(args.alpha150_json.resolve()),
        "cache_dir": str(cache_dir.resolve()),
        "cache_manifest": str((cache_dir / CACHE_MANIFEST_NAME).resolve()),
        "execution_panel": str(args.execution_panel.resolve()),
        "neutralization": applied_neutralization.manifest_payload(),
        "dataset_path": str(dataset_path.resolve()),
        "dataset_manifest": dataset_manifest,
        "training": {
            "selection": selection_summary,
            "final_refit": refit_summary,
        },
        "backtest": backtest_cfg,
    }
    _write_json_atomic(ctx.paths.manifests_dir / "run_manifest.json", run_manifest)
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=_json_default))
    print(f"Run directory: {ctx.paths.run_dir}")
    return ctx.paths.run_dir


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    try:
        run(parse_args())
    finally:
        gc.collect()
