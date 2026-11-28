"""Evaluation config validation and default resolution."""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from factor_kernel.factors import NeutralizationSpec
from factor_kernel.portfolio import (
    resolve_portfolio_v1_backtest_defaults,
    validate_portfolio_v1_eval_requirements,
)
from model_bench.core.execution_reference_config import (
    execution_reference_contract_enforced,
    resolve_execution_reference_config,
    validate_execution_reference_identity,
)
from model_bench.data.connector import resolve_relative_path

_EXPOSURE_DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")

DEFAULT_ERROR_METRICS = ["mse", "mae", "rmse"]
DEFAULT_IC_METRICS = [
    "ic_mean",
    "ic_std",
    "ic_ir",
    "ic_positive_ratio",
    "cumulative_ic_final",
]
DEFAULT_RANKIC_METRICS = [
    "rankic_mean",
    "rankic_std",
    "rankic_ir",
    "rankic_positive_ratio",
    "cumulative_rankic_final",
]
DEFAULT_FACTOR_METRICS = DEFAULT_IC_METRICS + DEFAULT_RANKIC_METRICS
DEFAULT_BACKTEST_METRICS = [
    "benchmark_annualized_return",
    "top_annualized_return",
    "top_annualized_volatility",
    "top_sharpe",
    "top_max_drawdown",
    "top_annualized_excess_return",
    "top_tracking_error",
    "top_information_ratio",
    "top_win_rate",
    "top_turnover",
    "spread_annualized_return",
    "spread_annualized_volatility",
    "spread_sharpe",
    "spread_max_drawdown",
    "spread_win_rate",
]


def _resolve_layered_top_k(backtest_cfg: dict[str, Any], *, normalize: bool) -> int:
    """Resolve layered diagnostic top-k while accepting the legacy alias."""
    layered_top_k: int | None = backtest_cfg.get("layered_top_k")
    legacy_top_k: int | None = backtest_cfg.get("top_k")

    if layered_top_k is not None and legacy_top_k is not None:
        if int(layered_top_k) != int(legacy_top_k):
            raise ValueError(
                "eval.backtest.layered_top_k conflicts with legacy "
                "eval.backtest.top_k; please keep only layered_top_k or set "
                "both to the same value during migration."
            )

    resolved = layered_top_k if layered_top_k is not None else legacy_top_k
    resolved_int = 1 if resolved is None else int(resolved)

    if normalize:
        backtest_cfg["layered_top_k"] = resolved_int
        backtest_cfg.pop("top_k", None)

    return resolved_int


def resolve_eval_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Populate evaluation defaults onto the resolved runtime config."""
    resolved = deepcopy(config)
    eval_cfg = resolved.setdefault("eval", {})

    eval_cfg.setdefault("enabled", False)
    eval_cfg.setdefault("input_run_dir", None)
    eval_cfg.setdefault("prediction_paths", {})
    eval_cfg.setdefault("prediction_splits", ["valid", "test"])
    eval_cfg.setdefault("feature_panel_path", None)
    eval_cfg.setdefault("load_feature_panel", False)
    eval_cfg.setdefault("horizons", None)

    raw_metrics = eval_cfg.get("metrics")
    eval_cfg["metrics"] = _resolve_metric_config(raw_metrics)

    backtest_cfg = eval_cfg.setdefault("backtest", {})
    backtest_cfg.setdefault("enabled", True)
    backtest_cfg.setdefault("engine", "layered")
    # Normalize the engine before any engine-specific defaults are derived, so that
    # case/whitespace variants resolve to the same contract.
    backtest_cfg["engine"] = str(backtest_cfg["engine"]).strip().lower()
    backtest_cfg.setdefault("layers", 10)
    _resolve_layered_top_k(backtest_cfg, normalize=True)
    backtest_cfg.setdefault("horizon", "1d")
    backtest_cfg.setdefault("long_only", True)
    backtest_cfg.setdefault("strategy_mode", "long_only")
    backtest_cfg.setdefault("non_overlapping_horizon_sampling", False)
    backtest_cfg.setdefault("tradability_filter", {"enabled": False})
    eval_cfg["backtest"] = resolve_portfolio_v1_backtest_defaults(backtest_cfg)

    reference_cfg = resolve_execution_reference_config(resolved)
    validate_execution_reference_identity(
        reference_cfg, enforce=execution_reference_contract_enforced(resolved)
    )
    if reference_cfg is not None:
        eval_cfg["backtest"]["reference"] = reference_cfg
        if eval_cfg["backtest"]["engine"] != "portfolio_v1":
            raise ValueError("backtest.reference is supported only by portfolio_v1.")
        for key in ("path", "dataset_store", "highfreq_config_path", "instrument_code_map_path"):
            if reference_cfg.get(key):
                reference_cfg[key] = resolve_relative_path(str(reference_cfg[key]), resolved)

    neutralization_cfg = eval_cfg.setdefault("neutralization", {})
    neutralization_cfg.setdefault("enabled", False)

    plots_cfg = eval_cfg.setdefault("plots", {})
    plots_cfg.setdefault("enabled", True)
    plots_cfg.setdefault("save_rankic_curve", True)
    plots_cfg.setdefault("save_layered_backtest", True)
    plots_cfg.setdefault("save_error_plot", True)

    return resolved


def validate_eval_config(config: dict[str, Any]) -> None:
    """Validate evaluation-specific config fields."""
    eval_cfg = config.get("eval", {})
    if not eval_cfg.get("enabled", False):
        return

    backtest_cfg = eval_cfg.get("backtest", {})
    prediction_splits = eval_cfg.get("prediction_splits", [])
    if not prediction_splits:
        raise ValueError("eval.prediction_splits cannot be empty.")

    metrics_cfg = eval_cfg.get("metrics", {})
    backtest_enabled = bool(eval_cfg.get("backtest", {}).get("enabled", False))
    if (
        not metrics_cfg.get("error")
        and not metrics_cfg.get("factor")
        and not metrics_cfg.get("backtest")
        and not backtest_enabled
    ):
        raise ValueError("At least one evaluation metric or backtest must be configured.")

    input_run_dir = eval_cfg.get("input_run_dir")
    if input_run_dir is not None and not Path(input_run_dir).exists():
        raise ValueError(f"eval.input_run_dir does not exist: {input_run_dir}")

    if eval_cfg.get("load_feature_panel", False):
        feature_panel_path = eval_cfg.get("feature_panel_path") or config.get("outputs", {}).get(
            "feature_panel_path"
        )
        if not feature_panel_path:
            raise ValueError(
                "eval.load_feature_panel=true requires eval.feature_panel_path "
                "or outputs.feature_panel_path to be set."
            )
        if not Path(feature_panel_path).exists():
            raise ValueError(f"Evaluation feature panel does not exist: {feature_panel_path}")

    benchmark_panel_path = eval_cfg.get("benchmark_panel_path") or eval_cfg.get("backtest", {}).get(
        "benchmark_panel_path"
    )
    if benchmark_panel_path and not Path(benchmark_panel_path).exists():
        raise ValueError(f"Evaluation benchmark panel does not exist: {benchmark_panel_path}")

    validate_eval_neutralization_config(eval_cfg.get("neutralization", {}))

    if backtest_cfg.get("enabled", False):
        engine = str(backtest_cfg.get("engine", "layered")).strip().lower()
        layers = int(backtest_cfg.get("layers", 0))
        layered_top_k = _resolve_layered_top_k(backtest_cfg, normalize=False)
        tradability_filter = backtest_cfg.get("tradability_filter", {})
        tradability_enabled = isinstance(tradability_filter, dict) and bool(
            tradability_filter.get("enabled", False)
        )
        if (
            tradability_enabled
            and engine in {"layered", "portfolio_v1"}
            and not bool(eval_cfg.get("load_feature_panel", False))
        ):
            raise ValueError(
                "eval.backtest.tradability_filter.enabled=true requires "
                "eval.load_feature_panel=true."
            )
        if engine == "layered":
            if layers <= 1:
                raise ValueError("eval.backtest.layers must be greater than 1.")
            if layered_top_k <= 0 or layered_top_k > layers:
                raise ValueError(
                    "eval.backtest.layered_top_k must be in [1, eval.backtest.layers]."
                )
        elif engine == "portfolio_v1":
            if layers <= 1:
                raise ValueError("eval.backtest.layers must be greater than 1.")
            if layered_top_k <= 0 or layered_top_k > layers:
                raise ValueError(
                    "For engine=portfolio_v1, eval.backtest.layered_top_k is only used by "
                    "layered diagnostics and must still be in [1, eval.backtest.layers]."
                )
            validate_portfolio_v1_eval_requirements(
                backtest_cfg,
                load_feature_panel=bool(eval_cfg.get("load_feature_panel", False)),
            )
        else:
            raise ValueError("eval.backtest.engine must be one of: layered, portfolio_v1.")


def validate_eval_neutralization_config(neutralization_cfg: Any) -> NeutralizationSpec | None:
    """Cross-field and existence checks for ``eval.neutralization`` (SPEC-0007).

    Returns the semantic spec when the stage is enabled, ``None`` otherwise. The
    structural shape is owned by ``core/config_spec.py``; this layer checks the
    things that need the filesystem or the kernel's numeric invariants.
    """
    if not isinstance(neutralization_cfg, dict) or not bool(
        neutralization_cfg.get("enabled", False)
    ):
        return None
    if not neutralization_cfg.get("exposures"):
        raise ValueError(
            "eval.neutralization.enabled=true requires at least one entry in "
            "eval.neutralization.exposures."
        )
    try:
        spec = NeutralizationSpec.from_config(neutralization_cfg)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid eval.neutralization configuration: {exc}") from exc
    exposure_digest = neutralization_cfg.get("exposure_digest")
    if exposure_digest is not None and not _EXPOSURE_DIGEST_PATTERN.fullmatch(str(exposure_digest)):
        raise ValueError(
            "eval.neutralization.exposure_digest must look like 'sha256:<64 hex>' "
            "(the value an unpinned run logs and writes to neutralization_metrics.json)."
        )
    exposure_panel_path = neutralization_cfg.get("exposure_panel_path")
    if not exposure_panel_path:
        raise ValueError(
            "eval.neutralization.enabled=true requires eval.neutralization.exposure_panel_path."
        )
    path = Path(str(exposure_panel_path))
    if path.suffix.lower() not in {".parquet", ".csv"}:
        raise ValueError("eval.neutralization.exposure_panel_path must be parquet or CSV.")
    if not path.is_file():
        raise ValueError(f"Neutralization exposure panel does not exist: {path}")
    return spec


def _resolve_metric_config(raw_metrics: Any) -> dict[str, list[str]]:
    """Normalize legacy eval.metrics formats into a structured mapping."""
    if isinstance(raw_metrics, dict):
        metrics = deepcopy(raw_metrics)
        metrics.setdefault("error", list(DEFAULT_ERROR_METRICS))
        metrics.setdefault("factor", list(DEFAULT_FACTOR_METRICS))
        metrics.setdefault("backtest", list(DEFAULT_BACKTEST_METRICS))
        metrics["error"] = [str(name).strip().lower() for name in metrics["error"]]
        metrics["factor"] = [str(name).strip().lower() for name in metrics["factor"]]
        metrics["backtest"] = [str(name).strip().lower() for name in metrics["backtest"]]
        return metrics

    if isinstance(raw_metrics, list):
        names = [str(name).strip().lower() for name in raw_metrics]
        error_metrics = [name for name in names if name in {"mse", "mae", "rmse"}]
        factor_metrics: list[str] = []
        if "ic" in names:
            factor_metrics.extend(DEFAULT_IC_METRICS)
        if "rankic" in names:
            factor_metrics.extend(DEFAULT_RANKIC_METRICS)
        if "icir" in names and "rankic_ir" not in factor_metrics:
            factor_metrics.append("rankic_ir")
        return {
            "error": error_metrics or list(DEFAULT_ERROR_METRICS),
            "factor": factor_metrics,
            "backtest": list(DEFAULT_BACKTEST_METRICS),
        }

    return {
        "error": list(DEFAULT_ERROR_METRICS),
        "factor": list(DEFAULT_FACTOR_METRICS),
        "backtest": list(DEFAULT_BACKTEST_METRICS),
    }
