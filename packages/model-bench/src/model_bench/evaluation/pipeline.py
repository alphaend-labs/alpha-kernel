"""Evaluation pipeline implementation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from factor_kernel.schemas import validate_feature_panel_for_eval, validate_prediction_frame
from model_bench.core.artifact_spec import write_stage_summary
from model_bench.core.context import RunContext
from model_bench.core.execution_reference_config import resolve_execution_reference_config
from model_bench.data.execution_reference import load_execution_reference

from .config import resolve_eval_defaults, validate_eval_config
from .evaluator import evaluate_all
from .io import (
    load_benchmark_panel,
    load_feature_panel,
    load_prediction_frame,
    load_qlib_benchmark_panel,
    resolve_benchmark_panel_path,
    resolve_feature_panel_path,
    resolve_prediction_paths,
    save_eval_frame,
    save_eval_metrics,
)
from .neutralization import apply_eval_neutralization, write_neutralization_artifacts
from .plots import (
    save_error_metric_plot,
    save_impact_cost_sensitivity_plot,
    save_layered_backtest_plot,
    save_rankic_curve,
)
from .report import build_eval_summary


def run_eval_pipeline(ctx: RunContext) -> dict[str, Any]:
    """Run evaluation on saved prediction artifacts."""
    resolved_config = resolve_eval_defaults(ctx.config)
    validate_eval_config(resolved_config)
    eval_cfg = resolved_config["eval"]
    # Keep the fully resolved evaluation settings next to every evaluation run.
    # Walk-forward audit consumes this file as the source of truth for engine,
    # horizons and sampling semantics; it must not rely on caller-supplied flags.
    save_eval_metrics(resolved_config, ctx.paths.manifests_dir / "eval_resolved_config.json")

    prediction_paths = resolve_prediction_paths(ctx, eval_cfg)
    prediction_frames: dict[str, Any] = {}
    for split, path in prediction_paths.items():
        frame = load_prediction_frame(path)
        validate_prediction_frame(frame)
        prediction_frames[split] = frame
        ctx.logger.info("Loaded %s predictions from %s", split, path)

    # SPEC-0007: optional pre-metrics / pre-backtest neutralization of every split.
    # Everything downstream (metrics, layered, portfolio_v1, capacity) sees the
    # residual signal; the raw predictions survive only in the audit artifacts.
    prediction_frames, neutralization_results, exposure_identity = apply_eval_neutralization(
        prediction_frames, eval_cfg, logger=ctx.logger
    )
    neutralization_payload: dict[str, Any] | None = None
    if neutralization_results:
        neutralization_cfg = eval_cfg["neutralization"]
        neutralization_payload = write_neutralization_artifacts(
            ctx.paths.metrics_dir,
            neutralization_results,
            exposure_panel_path=str(neutralization_cfg["exposure_panel_path"]),
            spec_config=neutralization_cfg,
            exposure_identity=exposure_identity,
        )
        save_eval_metrics(
            neutralization_payload, ctx.paths.metrics_dir / "neutralization_metrics.json"
        )

    feature_panel_path = None
    feature_panel_df = None
    if eval_cfg.get("load_feature_panel", False):
        feature_panel_path = resolve_feature_panel_path(resolved_config)
        if not feature_panel_path:
            raise ValueError("Failed to resolve feature panel path for evaluation.")
        feature_panel_df = load_feature_panel(feature_panel_path)
        validate_feature_panel_for_eval(feature_panel_df)
        ctx.logger.info("Loaded feature panel for evaluation from %s", feature_panel_path)

    benchmark_panel_source = None
    benchmark_panel_df = _load_optional_benchmark_panel(
        resolved_config,
        prediction_frames=prediction_frames,
        feature_panel_df=feature_panel_df,
    )
    if benchmark_panel_df is not None:
        benchmark_panel_source = _benchmark_panel_source(resolved_config)
        ctx.logger.info("Loaded benchmark panel for evaluation from %s", benchmark_panel_source)

    reference_panel_df = None
    reference_cfg = resolve_execution_reference_config(resolved_config)
    if reference_cfg is not None:
        if feature_panel_df is None:
            raise ValueError("backtest.reference requires a feature execution panel.")
        reference_panel_df = load_execution_reference(
            feature_panel_df,
            resolved_config,
            reference_scope="eval",
            limit_gate_mode=eval_cfg["backtest"]["execution"]["limit_gate_mode"],
        )

    results = evaluate_all(
        prediction_frames=prediction_frames,
        eval_config=eval_cfg,
        feature_panel_df=feature_panel_df,
        benchmark_panel_df=benchmark_panel_df,
        reference_panel_df=reference_panel_df,
    )

    for split, cost_manifest in results.get("cost_manifests", {}).items():
        save_eval_metrics(cost_manifest, ctx.paths.metrics_dir / f"{split}_cost_manifest.json")
    for split, reference_manifest in results.get("reference_manifests", {}).items():
        save_eval_metrics(
            reference_manifest, ctx.paths.metrics_dir / f"{split}_reference_manifest.json"
        )

    save_eval_metrics(results["error_metrics"], ctx.paths.metrics_dir / "error_metrics.json")
    save_eval_metrics(results["factor_metrics"], ctx.paths.metrics_dir / "factor_metrics.json")
    save_eval_metrics(results["backtest_metrics"], ctx.paths.metrics_dir / "backtest_metrics.json")
    if results["qlib_compatible_metrics"]:
        save_eval_metrics(
            results["qlib_compatible_metrics"],
            ctx.paths.metrics_dir / "qlib_compatible_metrics.json",
        )
    save_eval_metrics(
        results["diagnostic_metrics"], ctx.paths.metrics_dir / "diagnostic_metrics.json"
    )
    eval_metrics_payload: dict[str, Any] = {
        "error_metrics": results["error_metrics"],
        "factor_metrics": results["factor_metrics"],
        "backtest_metrics": results["backtest_metrics"],
        "qlib_compatible_metrics": results["qlib_compatible_metrics"],
        "diagnostic_metrics": results["diagnostic_metrics"],
    }
    if neutralization_payload is not None:
        eval_metrics_payload["neutralization"] = neutralization_payload["splits"]
    save_eval_metrics(eval_metrics_payload, ctx.paths.metrics_dir / "eval_metrics.json")

    for split, df in results["ic_frames"].items():
        if not df.empty:
            save_eval_frame(df, ctx.paths.metrics_dir / f"{split}_ic.parquet")
    for split, df in results["rankic_frames"].items():
        if not df.empty:
            save_eval_frame(df, ctx.paths.metrics_dir / f"{split}_rankic.parquet")
    for split, df in results["layer_returns_frames"].items():
        if not df.empty:
            save_eval_frame(df, ctx.paths.metrics_dir / f"{split}_layer_returns.parquet")
    for split, df in results["portfolio_frames"].items():
        if not df.empty:
            save_eval_frame(df, ctx.paths.metrics_dir / f"{split}_portfolio_curve.parquet")
    for split, df in results.get("target_weight_frames", {}).items():
        if not df.empty:
            save_eval_frame(df, ctx.paths.metrics_dir / f"{split}_target_weights.parquet")
    for split, df in results.get("order_frames", {}).items():
        if not df.empty:
            save_eval_frame(df, ctx.paths.metrics_dir / f"{split}_orders.parquet")
    for split, df in results.get("fill_frames", {}).items():
        if not df.empty:
            save_eval_frame(df, ctx.paths.metrics_dir / f"{split}_fills.parquet")
    for split, df in results.get("holding_frames", {}).items():
        if not df.empty:
            save_eval_frame(df, ctx.paths.metrics_dir / f"{split}_daily_holdings.parquet")
    for split, df in results.get("account_frames", {}).items():
        if not df.empty:
            save_eval_frame(df, ctx.paths.metrics_dir / f"{split}_daily_account.parquet")
    figure_paths: dict[str, str] = {}
    plot_cfg = eval_cfg.get("plots", {})
    if plot_cfg.get("enabled", True):
        if plot_cfg.get("save_error_plot", True):
            error_plot_path = save_error_metric_plot(
                results["error_metrics"],
                ctx.paths.figures_dir / "prediction_error_curves.png",
            )
            if error_plot_path:
                figure_paths["prediction_error_curves"] = error_plot_path
        if plot_cfg.get("save_rankic_curve", True):
            rankic_plot_path = save_rankic_curve(
                results["rankic_frames"],
                ctx.paths.figures_dir / "rankic_curve.png",
            )
            if rankic_plot_path:
                figure_paths["rankic_curve"] = rankic_plot_path
        if plot_cfg.get("save_layered_backtest", True):
            backtest_plot_path = save_layered_backtest_plot(
                results["layer_returns_frames"],
                results["portfolio_frames"],
                ctx.paths.figures_dir / "layered_backtest.png",
            )
            if backtest_plot_path:
                figure_paths["layered_backtest"] = backtest_plot_path

    capacity_summary_dict: dict[str, Any] | None = None
    backtest_cfg = eval_cfg.get("backtest", {})
    exec_cfg = backtest_cfg.get("execution", {})
    impact_model = str(exec_cfg.get("impact_model", "disabled")).strip().lower()
    capacity_cfg = backtest_cfg.get("capacity", {})
    capacity_enabled = bool(capacity_cfg.get("enabled", False)) or (impact_model != "disabled")

    if (
        backtest_cfg.get("enabled", False)
        and str(backtest_cfg.get("engine", "")).strip().lower() == "portfolio_v1"
        and capacity_enabled
    ):
        primary_split = (
            "test"
            if "test" in prediction_frames
            else ("valid" if "valid" in prediction_frames else next(iter(prediction_frames), None))
        )
        if primary_split and feature_panel_df is not None:
            from factor_kernel.portfolio import (
                CapacityConstraints,
                build_portfolio_backtest_input,
                run_capital_sensitivity_analysis,
            )

            constraints = CapacityConstraints(
                max_participation_rate=float(capacity_cfg.get("max_participation_rate", 0.10)),
                max_impact_bps=float(capacity_cfg.get("max_impact_bps", 50.0)),
            )
            multipliers = capacity_cfg.get("multipliers")
            backtest_input = build_portfolio_backtest_input(
                prediction_df=prediction_frames[primary_split],
                execution_panel_df=feature_panel_df,
                backtest_cfg=backtest_cfg,
                metric_names=eval_cfg.get("metrics", {}).get("backtest"),
                benchmark_panel_df=benchmark_panel_df,
                check_adv_warmup=True,
                reference_frame=reference_panel_df,
            )
            cap_summary, sens_df = run_capital_sensitivity_analysis(
                backtest_input=backtest_input,
                multipliers=multipliers,
                constraints=constraints,
            )
            capacity_summary_dict = cap_summary.to_dict()
            capacity_summary_dict["split"] = primary_split
            capacity_summary_dict["execution"] = {
                "impact_model": backtest_input.impact_model,
                "impact_coefficient": backtest_input.impact_coefficient,
                "impact_exponent": backtest_input.impact_exponent,
                "impact_max_bps": backtest_input.impact_max_bps,
                "adv_window": backtest_input.adv_window,
            }
            save_eval_frame(sens_df, ctx.paths.metrics_dir / "capital_sensitivity.parquet")
            save_eval_metrics(
                capacity_summary_dict, ctx.paths.metrics_dir / "capacity_summary.json"
            )
            if plot_cfg.get("enabled", True) and plot_cfg.get("save_impact_cost_sensitivity", True):
                sensitivity_plot_path = save_impact_cost_sensitivity_plot(
                    sens_df,
                    ctx.paths.figures_dir / "impact_cost_sensitivity.png",
                    capacity_summary=capacity_summary_dict,
                )
                if sensitivity_plot_path:
                    figure_paths["impact_cost_sensitivity"] = sensitivity_plot_path

    summary = build_eval_summary(
        input_run_dir=eval_cfg.get("input_run_dir"),
        prediction_paths={split: str(path) for split, path in prediction_paths.items()},
        error_metrics=results["error_metrics"],
        factor_metrics=results["factor_metrics"],
        backtest_metrics=results["backtest_metrics"],
        qlib_compatible_metrics=results["qlib_compatible_metrics"],
        diagnostic_metrics=results["diagnostic_metrics"],
        figure_paths=figure_paths,
        feature_panel_path=feature_panel_path,
        benchmark_panel_source=benchmark_panel_source,
        capacity_summary=capacity_summary_dict,
        neutralization=neutralization_payload,
    )
    if results.get("cost_manifests"):
        summary["costs"] = results["cost_manifests"]
    if results.get("reference_manifests"):
        summary["reference"] = results["reference_manifests"]
    write_stage_summary(ctx.paths.manifests_dir, "eval_stage_summary.json", summary)
    ctx.logger.info("Evaluation stage completed for splits: %s", sorted(prediction_paths.keys()))
    return summary


def _load_optional_benchmark_panel(
    config: dict[str, Any],
    *,
    prediction_frames: dict[str, pd.DataFrame],
    feature_panel_df: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Load benchmark panel from parquet or qlib when configured."""
    eval_cfg = config.get("eval", {})
    backtest_cfg = eval_cfg.get("backtest", {})
    if not bool(backtest_cfg.get("enabled", False)):
        return None
    if str(backtest_cfg.get("engine", "layered")).strip().lower() != "portfolio_v1":
        return None

    benchmark_path = resolve_benchmark_panel_path(config)
    if benchmark_path:
        return load_benchmark_panel(benchmark_path)

    benchmark_instrument = backtest_cfg.get("benchmark")
    if not benchmark_instrument:
        return None

    data_cfg = config.get("data", {})
    provider_uri = data_cfg.get("provider_uri")
    if not provider_uri:
        raise ValueError(
            "eval.backtest.benchmark requires data.provider_uri when "
            "eval.benchmark_panel_path is not set."
        )
    start_time, end_time = _infer_benchmark_date_range(
        prediction_frames=prediction_frames,
        feature_panel_df=feature_panel_df,
    )
    return load_qlib_benchmark_panel(
        provider_uri=str(provider_uri),
        instrument=str(benchmark_instrument),
        start_time=start_time,
        end_time=end_time,
        freq=str(data_cfg.get("freq", "day")),
        region=str(data_cfg.get("region", "cn")),
    )


def _infer_benchmark_date_range(
    *,
    prediction_frames: dict[str, pd.DataFrame],
    feature_panel_df: pd.DataFrame | None,
) -> tuple[str, str]:
    """Infer a benchmark date range covering the loaded evaluation inputs."""
    frames: list[pd.DataFrame] = []
    if feature_panel_df is not None and not feature_panel_df.empty:
        frames.append(feature_panel_df[["datetime"]])
    frames.extend(frame[["datetime"]] for frame in prediction_frames.values() if not frame.empty)
    if not frames:
        raise ValueError("Cannot infer benchmark date range from empty evaluation inputs.")
    dates = pd.to_datetime(pd.concat(frames, ignore_index=True)["datetime"]).dropna()
    if dates.empty:
        raise ValueError("Cannot infer benchmark date range from missing datetimes.")
    return str(dates.min().date()), str(dates.max().date())


def _benchmark_panel_source(config: dict[str, Any]) -> str:
    path = resolve_benchmark_panel_path(config)
    if path:
        return path
    benchmark = config.get("eval", {}).get("backtest", {}).get("benchmark")
    return f"qlib:{benchmark}" if benchmark else "none"
