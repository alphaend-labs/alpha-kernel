"""Visualization helpers for factor portfolio backtest reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def save_factor_portfolio_figures(
    *,
    performance_df: pd.DataFrame,
    period_metrics_df: pd.DataFrame,
    curve_dir: str | Path,
    output_dir: str | Path,
    top_n: int = 10,
) -> dict[str, str]:
    """Write standard factor portfolio summary figures."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    path = save_return_ir_scatter(performance_df, out_dir / "portfolio_return_ir_scatter.png")
    if path is not None:
        paths["return_ir_scatter"] = path

    path = save_yearly_return_heatmap(
        period_metrics_df,
        out_dir / "portfolio_yearly_return_heatmap.png",
        top_n=top_n,
    )
    if path is not None:
        paths["yearly_return_heatmap"] = path

    path = save_top_factor_cumulative_curves(
        performance_df=performance_df,
        curve_dir=curve_dir,
        path=out_dir / "portfolio_top_factor_curves.png",
        top_n=top_n,
    )
    if path is not None:
        paths["top_factor_curves"] = path

    return paths


def save_return_ir_scatter(performance_df: pd.DataFrame, path: str | Path) -> str | None:
    required = {"portfolio_top_information_ratio", "portfolio_top_annualized_return"}
    if performance_df.empty or not required.issubset(performance_df.columns):
        return None
    work = performance_df.copy()
    work["portfolio_top_information_ratio"] = pd.to_numeric(
        work["portfolio_top_information_ratio"], errors="coerce"
    )
    work["portfolio_top_annualized_return"] = pd.to_numeric(
        work["portfolio_top_annualized_return"], errors="coerce"
    )
    if "portfolio_top_turnover" in work.columns:
        colors = pd.to_numeric(work["portfolio_top_turnover"], errors="coerce")
    else:
        colors = pd.Series(0.0, index=work.index)
    work = work.dropna(
        subset=["portfolio_top_information_ratio", "portfolio_top_annualized_return"]
    )
    if work.empty:
        return None

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(
        work["portfolio_top_information_ratio"],
        work["portfolio_top_annualized_return"],
        c=colors.loc[work.index],
        cmap="viridis",
        alpha=0.82,
        edgecolors="white",
        linewidths=0.4,
    )
    ax.axhline(0.0, color="#444444", linewidth=1.0, alpha=0.5)
    ax.axvline(0.0, color="#444444", linewidth=1.0, alpha=0.5)
    ax.set_title("Factor Portfolio Return vs Information Ratio")
    ax.set_xlabel("Portfolio Information Ratio")
    ax.set_ylabel("Annualized Return")
    ax.grid(True, alpha=0.25)
    fig.colorbar(scatter, ax=ax, label="Average Turnover")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def save_yearly_return_heatmap(
    period_metrics_df: pd.DataFrame,
    path: str | Path,
    *,
    top_n: int = 30,
) -> str | None:
    required = {"factor_id", "factor_name", "period", "top_annualized_return"}
    if period_metrics_df.empty or not required.issubset(period_metrics_df.columns):
        return None
    yearly = period_metrics_df[period_metrics_df["period"].astype(str) != "global"].copy()
    if yearly.empty:
        return None
    global_df = period_metrics_df[period_metrics_df["period"].astype(str) == "global"].copy()
    global_df["top_information_ratio"] = pd.to_numeric(
        global_df.get("top_information_ratio", 0.0), errors="coerce"
    )
    selected = (
        global_df.sort_values("top_information_ratio", ascending=False)
        .head(int(top_n))["factor_id"]
        .astype(str)
        .tolist()
    )
    if selected:
        yearly = yearly[yearly["factor_id"].astype(str).isin(selected)].copy()
    yearly["label"] = yearly["factor_id"].astype(str) + " " + yearly["factor_name"].astype(str)
    yearly["top_annualized_return"] = pd.to_numeric(
        yearly["top_annualized_return"], errors="coerce"
    )
    pivot = yearly.pivot_table(
        index="label",
        columns="period",
        values="top_annualized_return",
        aggfunc="mean",
    )
    if pivot.empty:
        return None
    pivot = pivot.sort_index(axis=1)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig_height = max(6.0, min(18.0, 0.35 * len(pivot) + 2.0))
    fig, ax = plt.subplots(figsize=(11, fig_height))
    vmax = float(pivot.abs().max().max())
    vmax = max(vmax, 1.0e-6)
    image = ax.imshow(
        pivot.to_numpy(dtype=float), aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax
    )
    ax.set_xticks(range(len(pivot.columns)), labels=[str(col) for col in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), labels=list(pivot.index), fontsize=8)
    ax.set_title("Annualized Return by Factor and Year")
    fig.colorbar(image, ax=ax, label="Annualized Return")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def save_top_factor_cumulative_curves(
    *,
    performance_df: pd.DataFrame,
    curve_dir: str | Path,
    path: str | Path,
    top_n: int = 10,
) -> str | None:
    required = {"factor_id", "factor_name", "portfolio_top_information_ratio"}
    if performance_df.empty or not required.issubset(performance_df.columns):
        return None
    work = performance_df.copy()
    work["portfolio_top_information_ratio"] = pd.to_numeric(
        work["portfolio_top_information_ratio"], errors="coerce"
    )
    top = (
        work.dropna(subset=["portfolio_top_information_ratio"])
        .sort_values("portfolio_top_information_ratio", ascending=False)
        .head(int(top_n))
    )
    if top.empty:
        return None

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 7))
    curve_root = Path(curve_dir)
    plotted = 0
    # itertuples yields dynamic namedtuples the IDE checker types as bare
    # ``(Any, ...)`` tuples, so cast to Any to resolve ``row.<field>`` below.
    for row in cast(Any, top.itertuples(index=False)):
        curve_path = curve_root / f"{row.factor_id}_portfolio_curve.parquet"
        if not curve_path.exists():
            continue
        curve = pd.read_parquet(curve_path)
        if curve.empty or "cumulative_top_return" not in curve.columns:
            continue
        label = f"{row.factor_id} {row.factor_name}"
        ax.plot(
            pd.to_datetime(curve["datetime"]),
            curve["cumulative_top_return"],
            linewidth=1.8,
            label=label[:70],
        )
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        return None

    ax.axhline(0.0, color="#444444", linewidth=1.0, alpha=0.5)
    ax.set_title("Top Factor Portfolio Cumulative Returns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def save_single_factor_portfolio_figure(
    portfolio_curve: pd.DataFrame,
    path: str | Path,
    *,
    factor_id: str = "",
    factor_name: str = "",
) -> str | None:
    """Write one factor's portfolio diagnostics as a compact multi-panel figure."""
    required = {"datetime", "top_return", "benchmark_return", "top_turnover", "cost_drag"}
    if portfolio_curve.empty or not required.issubset(portfolio_curve.columns):
        return None
    curve = _prepare_curve_for_plot(portfolio_curve)
    if curve.empty:
        return None

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(13, 12),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.2, 1.2, 1.2]},
    )
    dates = pd.to_datetime(curve["datetime"])
    title_parts = [part for part in [factor_id, factor_name] if part]
    fig.suptitle(" ".join(title_parts) or "Single Factor Portfolio Diagnostics", fontsize=14)

    axes[0].plot(dates, curve["cumulative_top_return"], label="Net portfolio", linewidth=1.8)
    axes[0].plot(
        dates,
        curve["cumulative_gross_return"],
        label="Gross portfolio",
        linewidth=1.3,
        alpha=0.8,
    )
    axes[0].plot(
        dates,
        curve["cumulative_benchmark_return"],
        label="Benchmark",
        linewidth=1.3,
        alpha=0.8,
    )
    axes[0].plot(
        dates,
        curve["cumulative_top_relative_return"],
        label="Relative to benchmark",
        linewidth=1.3,
        alpha=0.8,
    )
    axes[0].axhline(0.0, color="#444444", linewidth=1.0, alpha=0.45)
    axes[0].set_ylabel("Cumulative return")
    axes[0].legend(loc="upper left", ncols=2, fontsize=9)
    axes[0].grid(True, alpha=0.25)

    axes[1].fill_between(dates, curve["drawdown"], 0.0, color="#b54a4a", alpha=0.35)
    axes[1].plot(dates, curve["drawdown"], color="#8f2f2f", linewidth=1.0)
    axes[1].set_ylabel("Drawdown")
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(dates, curve["top_return"], label="Portfolio", linewidth=1.0, alpha=0.85)
    axes[2].plot(
        dates,
        curve["benchmark_return"],
        label="Benchmark",
        linewidth=1.0,
        alpha=0.75,
    )
    axes[2].axhline(0.0, color="#444444", linewidth=1.0, alpha=0.45)
    axes[2].set_ylabel("Daily return")
    axes[2].legend(loc="upper left", ncols=2, fontsize=9)
    axes[2].grid(True, alpha=0.25)

    axes[3].bar(dates, curve["top_turnover"], label="Turnover", color="#4c78a8", alpha=0.45)
    axes[3].plot(
        dates,
        curve["cost_drag"],
        label="Cost drag",
        color="#f58518",
        linewidth=1.2,
    )
    axes[3].set_ylabel("Turnover / cost")
    axes[3].legend(loc="upper left", ncols=2, fontsize=9)
    axes[3].grid(True, alpha=0.25)
    axes[3].set_xlabel("Date")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def save_single_factor_portfolio_figures_from_run(
    run_dir: str | Path,
    *,
    factor_ids: list[str] | None = None,
    top_n: int | None = 10,
    rank_metric: str = "portfolio_top_information_ratio",
    output_dir: str | Path | None = None,
) -> dict[str, str]:
    """Write single-factor diagnostic figures from a portfolio_compare run directory."""
    run_path = Path(run_dir)
    curve_dir = run_path / "portfolio"
    if not curve_dir.exists():
        raise FileNotFoundError(f"Portfolio curve directory not found: {curve_dir}")
    performance_df = _read_performance_table(run_path)
    selected = _select_factor_ids(
        curve_dir=curve_dir,
        performance_df=performance_df,
        factor_ids=factor_ids,
        top_n=top_n,
        rank_metric=rank_metric,
    )
    out_dir = Path(output_dir) if output_dir is not None else run_path / "figures/single_factor"
    out: dict[str, str] = {}
    for factor_id in selected:
        curve_path = curve_dir / f"{factor_id}_portfolio_curve.parquet"
        if not curve_path.exists():
            continue
        factor_name = _factor_name(performance_df, factor_id)
        path = save_single_factor_portfolio_figure(
            pd.read_parquet(curve_path),
            out_dir / f"{factor_id}_portfolio_diagnostics.png",
            factor_id=factor_id,
            factor_name=factor_name,
        )
        if path is not None:
            out[factor_id] = path
    return out


def _prepare_curve_for_plot(portfolio_curve: pd.DataFrame) -> pd.DataFrame:
    curve = portfolio_curve.copy()
    curve["datetime"] = pd.to_datetime(curve["datetime"])
    for col in ["top_return", "benchmark_return", "top_turnover", "cost_drag"]:
        curve[col] = pd.to_numeric(curve[col], errors="coerce")
    curve = curve.dropna(subset=["datetime", "top_return", "benchmark_return"]).sort_values(
        "datetime"
    )
    if curve.empty:
        return curve
    _ensure_cumulative(curve, return_col="top_return", cumulative_col="cumulative_top_return")
    _ensure_cumulative(
        curve,
        return_col="gross_return",
        cumulative_col="cumulative_gross_return",
        fallback_return_col="top_return",
    )
    _ensure_cumulative(
        curve,
        return_col="benchmark_return",
        cumulative_col="cumulative_benchmark_return",
    )
    if "cumulative_top_relative_return" not in curve.columns:
        top_nav = 1.0 + curve["cumulative_top_return"].astype(float)
        benchmark_nav = (1.0 + curve["cumulative_benchmark_return"].astype(float)).clip(
            lower=1.0e-12
        )
        curve["cumulative_top_relative_return"] = top_nav / benchmark_nav - 1.0
    top_nav = 1.0 + curve["cumulative_top_return"].astype(float)
    curve["drawdown"] = top_nav / top_nav.cummax().clip(lower=1.0e-12) - 1.0
    curve["top_turnover"] = curve["top_turnover"].fillna(0.0)
    curve["cost_drag"] = curve["cost_drag"].fillna(0.0)
    return curve


def _ensure_cumulative(
    curve: pd.DataFrame,
    *,
    return_col: str,
    cumulative_col: str,
    fallback_return_col: str | None = None,
) -> None:
    if cumulative_col in curve.columns:
        curve[cumulative_col] = pd.to_numeric(curve[cumulative_col], errors="coerce").fillna(0.0)
        return
    source_col = return_col if return_col in curve.columns else fallback_return_col
    if source_col is None or source_col not in curve.columns:
        curve[cumulative_col] = 0.0
        return
    returns = pd.to_numeric(curve[source_col], errors="coerce").fillna(0.0)
    curve[cumulative_col] = np.cumprod(1.0 + returns.to_numpy(dtype=float)) - 1.0


def _read_performance_table(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "metrics/factor_performance_by_factor.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _select_factor_ids(
    *,
    curve_dir: Path,
    performance_df: pd.DataFrame,
    factor_ids: list[str] | None,
    top_n: int | None,
    rank_metric: str,
) -> list[str]:
    if factor_ids:
        return [str(factor_id) for factor_id in factor_ids]
    if not performance_df.empty and {"factor_id", rank_metric}.issubset(performance_df.columns):
        work = performance_df.copy()
        work[rank_metric] = pd.to_numeric(work[rank_metric], errors="coerce")
        work = work.dropna(subset=[rank_metric]).sort_values(rank_metric, ascending=False)
        if top_n is not None:
            work = work.head(int(top_n))
        return work["factor_id"].astype(str).tolist()
    curve_ids = sorted(
        path.name.removesuffix("_portfolio_curve.parquet")
        for path in curve_dir.glob("*_portfolio_curve.parquet")
    )
    return curve_ids if top_n is None else curve_ids[: int(top_n)]


def _factor_name(performance_df: pd.DataFrame, factor_id: str) -> str:
    if performance_df.empty or not {"factor_id", "factor_name"}.issubset(performance_df.columns):
        return ""
    rows = performance_df[performance_df["factor_id"].astype(str).eq(str(factor_id))]
    if rows.empty:
        return ""
    return str(rows.iloc[0]["factor_name"])


__all__ = [
    "save_factor_portfolio_figures",
    "save_return_ir_scatter",
    "save_single_factor_portfolio_figure",
    "save_single_factor_portfolio_figures_from_run",
    "save_top_factor_cumulative_curves",
    "save_yearly_return_heatmap",
]
