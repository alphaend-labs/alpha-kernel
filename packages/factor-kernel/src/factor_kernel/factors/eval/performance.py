"""Flatten factor backtest results and compare metric families."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from ..specs import (
    FactorLayeredBacktestResult,
    FactorPerformanceRecord,
    FactorPortfolioBacktestResult,
    FactorSpec,
)
from .layered import summarize_factor_performance

DEFAULT_REFERENCE_METRIC_MAP = {
    "reference_rank_ic": "Rank IC",
    "reference_icir": "ICIR",
    "reference_ic": "IC",
    "reference_rank_icir": "Rank ICIR",
    "reference_1d_with_cost_ir": "1day.excess_return_with_cost.information_ratio",
    "reference_1d_with_cost_max_drawdown": "1day.excess_return_with_cost.max_drawdown",
    "reference_1d_with_cost_annualized_return": "1day.excess_return_with_cost.annualized_return",
}

DEFAULT_CORRELATION_PAIRS = [
    ("layered_rankic_mean", "portfolio_top_annualized_return"),
    ("layered_rankic_ir", "portfolio_top_information_ratio"),
    ("layered_top_annualized_return", "portfolio_top_annualized_return"),
    ("layered_top_information_ratio", "portfolio_top_information_ratio"),
    ("layered_top_annualized_excess_return", "portfolio_top_annualized_excess_return"),
    ("layered_spread_annualized_return", "portfolio_top_annualized_excess_return"),
    ("layered_top_turnover", "portfolio_top_turnover"),
    ("reference_rank_ic", "layered_rankic_mean"),
    ("reference_rank_icir", "layered_rankic_ir"),
    ("reference_1d_with_cost_ir", "portfolio_top_information_ratio"),
    ("reference_1d_with_cost_annualized_return", "portfolio_top_annualized_return"),
    ("reference_1d_with_cost_max_drawdown", "portfolio_top_max_drawdown"),
]


def build_factor_performance_row(
    spec: FactorSpec,
    *,
    window_name: str,
    factor_sign: float,
    support_status: str = "success",
    layered_result: FactorLayeredBacktestResult | None = None,
    portfolio_result: FactorPortfolioBacktestResult | None = None,
    reference_metric_map: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> FactorPerformanceRecord:
    """Flatten one factor's layered/portfolio/reference metrics into one row."""
    values: dict[str, Any] = {
        "factor_id": spec.factor_id,
        "factor_name": spec.factor_name,
        "expression": spec.expression,
        "source_row": spec.source_row,
        "source_file": spec.source_file,
        "window_name": str(window_name),
        "factor_sign": float(factor_sign),
        "support_status": str(support_status),
    }
    values.update(_reference_metrics(spec, reference_metric_map or DEFAULT_REFERENCE_METRIC_MAP))
    if layered_result is not None:
        values.update(_layered_metrics(layered_result))
    if portfolio_result is not None:
        values.update(_portfolio_metrics(portfolio_result))
    if extra:
        values.update(extra)
    return FactorPerformanceRecord(values=values)


def build_factor_performance_frame(
    records: Iterable[FactorPerformanceRecord | dict[str, Any]],
) -> pd.DataFrame:
    """Build a stable wide performance table from records."""
    rows = [
        record.to_dict() if isinstance(record, FactorPerformanceRecord) else dict(record)
        for record in records
    ]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    front_cols = [
        "factor_id",
        "factor_name",
        "window_name",
        "factor_sign",
        "support_status",
        "source_row",
        "source_file",
        "expression",
    ]
    ordered = [col for col in front_cols if col in df.columns]
    ordered.extend(col for col in df.columns if col not in ordered)
    return df[ordered]


def compute_metric_correlation_summary(
    performance_df: pd.DataFrame,
    *,
    metric_pairs: list[tuple[str, str]] | None = None,
    group_cols: list[str] | None = None,
    methods: tuple[str, ...] = ("pearson", "spearman"),
) -> pd.DataFrame:
    """Compute point-to-point metric correlations for reporting and analysis."""
    pairs = metric_pairs or DEFAULT_CORRELATION_PAIRS
    groups = group_cols or []
    if performance_df.empty:
        return pd.DataFrame(
            columns=pd.Index(
                [
                    *groups,
                    "metric_x",
                    "metric_y",
                    "method",
                    "correlation",
                    "n",
                    "sign_agreement_ratio",
                ]
            )
        )

    frames: list[pd.DataFrame]
    if groups:
        frames = [group for _, group in performance_df.groupby(groups, dropna=False, sort=True)]
    else:
        frames = [performance_df]

    rows: list[dict[str, Any]] = []
    for frame in frames:
        group_values = {col: frame[col].iloc[0] for col in groups}
        for metric_x, metric_y in pairs:
            if metric_x not in frame.columns or metric_y not in frame.columns:
                continue
            pair_df = frame[[metric_x, metric_y]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair_df) < 2:
                continue
            if (
                pair_df[metric_x].nunique(dropna=True) < 2
                or pair_df[metric_y].nunique(dropna=True) < 2
            ):
                continue
            sign_agreement = _sign_agreement_ratio(pair_df[metric_x], pair_df[metric_y])
            for method in methods:
                corr = pair_df[metric_x].corr(pair_df[metric_y], method=method)
                if pd.isna(corr):
                    continue
                rows.append(
                    {
                        **group_values,
                        "metric_x": metric_x,
                        "metric_y": metric_y,
                        "method": method,
                        "correlation": float(corr),
                        "n": int(len(pair_df)),
                        "sign_agreement_ratio": sign_agreement,
                    }
                )
    return pd.DataFrame(rows)


def _reference_metrics(
    spec: FactorSpec,
    reference_metric_map: dict[str, str],
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for output_col, metadata_col in reference_metric_map.items():
        if metadata_col in spec.metadata:
            values[output_col] = spec.metadata.get(metadata_col)
    return values


def _layered_metrics(result: FactorLayeredBacktestResult) -> dict[str, Any]:
    values: dict[str, Any] = summarize_factor_performance(result)
    values.update(_prefix_metrics(result.signal_stats, "signal"))
    return values


def _portfolio_metrics(result: FactorPortfolioBacktestResult) -> dict[str, Any]:
    backtest = result.backtest_result
    values: dict[str, Any] = {}
    values.update(_prefix_metrics(getattr(backtest, "metrics", {}), "portfolio"))
    values.update(_prefix_metrics(getattr(backtest, "diagnostics", {}), "portfolio"))
    values.update(_prefix_metrics(result.signal_stats, "signal"))
    return values


def _prefix_metrics(metrics: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}_{_normalize_metric_name(key)}": value for key, value in metrics.items()}


def _normalize_metric_name(name: str) -> str:
    return str(name).strip().lower().replace("/", "_").replace(".", "_").replace(" ", "_")


def _sign_agreement_ratio(left: pd.Series, right: pd.Series) -> float:
    left_sign = np.sign(left.to_numpy(dtype=np.float64))
    right_sign = np.sign(right.to_numpy(dtype=np.float64))
    valid = (left_sign != 0.0) & (right_sign != 0.0)
    if not valid.any():
        return 0.0
    return float(np.mean(left_sign[valid] == right_sign[valid]))


__all__ = [
    "DEFAULT_CORRELATION_PAIRS",
    "DEFAULT_REFERENCE_METRIC_MAP",
    "build_factor_performance_frame",
    "build_factor_performance_row",
    "compute_metric_correlation_summary",
]
