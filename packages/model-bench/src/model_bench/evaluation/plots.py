"""Plotting helpers for evaluation artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

_HORIZON_COLORS = {
    "h0": "#1f77b4",
    "h1": "#ff7f0e",
    "h2": "#2ca02c",
    "5m": "#1f77b4",
    "15m": "#ff7f0e",
    "30m": "#2ca02c",
}
_FALLBACK_COLORS = [
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]
_PORTFOLIO_LINESTYLES = {
    "benchmark": ":",
    "top": "-",
    "top_excess": "--",
    "spread": "-.",
}
_PORTFOLIO_COLORS = {
    "benchmark": "#6f6f6f",
    "top": "#1f77b4",
    "top_excess": "#ff7f0e",
    "spread": "#2ca02c",
}
_SPLIT_ALPHA = {
    "valid": 0.95,
    "val": 0.95,
    "test": 0.62,
}


def save_error_metric_plot(
    error_metrics_by_split: dict[str, dict[str, float]],
    path: str | Path,
) -> str | None:
    """Save a grouped bar chart for overall error metrics."""
    rows: list[dict[str, object]] = []
    for split, metrics in error_metrics_by_split.items():
        for key, value in metrics.items():
            if "/" in key:
                metric_name, horizon = key.split("/", 1)
            else:
                metric_name, horizon = key, "overall"
            rows.append(
                {
                    "split": split,
                    "metric": metric_name,
                    "horizon": horizon,
                    "value": float(value),
                }
            )

    if not rows:
        return None

    df = pd.DataFrame(rows)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    splits = list(df["split"].drop_duplicates())
    fig, axes = plt.subplots(len(splits), 1, figsize=(10, 4 * len(splits)), squeeze=False)
    for idx, split in enumerate(splits):
        ax = axes[idx, 0]
        split_df = df[df["split"] == split]
        pivot = split_df.pivot(index="horizon", columns="metric", values="value").sort_index()
        pivot.plot(kind="bar", ax=ax, rot=0)
        ax.set_title(f"Prediction Error Metrics: {split}")
        ax.set_xlabel("Horizon")
        ax.set_ylabel("Metric Value")
        ax.grid(True, alpha=0.3)
        ax.legend(title="Metric")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)


def save_rankic_curve(
    rankic_frames_by_split: dict[str, pd.DataFrame],
    path: str | Path,
) -> str | None:
    """Save cumulative RankIC curves."""
    non_empty = {split: df for split, df in rankic_frames_by_split.items() if not df.empty}
    if not non_empty:
        return None

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    for split, df in non_empty.items():
        ordered = df.sort_values(["horizon", "datetime"])
        for horizon, group in ordered.groupby("horizon", sort=True):
            plt.plot(
                pd.to_datetime(group["datetime"]),
                group["cumulative_rankic"],
                linewidth=2,
                label=f"{split}:{horizon}",
            )

    plt.xlabel("Datetime")
    plt.ylabel("Cumulative RankIC")
    plt.title("RankIC Curves")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)


def save_layered_backtest_plot(
    layer_returns_by_split: dict[str, pd.DataFrame],
    portfolio_frames_by_split: dict[str, pd.DataFrame],
    path: str | Path,
) -> str | None:
    """Save layered backtest curves."""
    if not any(not frame.empty for frame in portfolio_frames_by_split.values()):
        return None

    has_layer_curves = any(not df.empty for df in layer_returns_by_split.values())
    has_portfolio_holdings_curves = any(
        (not df.empty) and ("gross_return" in df.columns)
        for df in portfolio_frames_by_split.values()
    )
    if has_portfolio_holdings_curves and has_layer_curves:
        return _save_portfolio_with_layers_plot(
            portfolio_frames_by_split=portfolio_frames_by_split,
            layer_returns_by_split=layer_returns_by_split,
            path=path,
        )
    if has_portfolio_holdings_curves and not has_layer_curves:
        return _save_portfolio_backtest_plot(portfolio_frames_by_split, path)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    horizons = _collect_plot_horizons(portfolio_frames_by_split, layer_returns_by_split)
    if len(horizons) > 1:
        return _save_layered_backtest_plot_by_horizon(
            layer_returns_by_split=layer_returns_by_split,
            portfolio_frames_by_split=portfolio_frames_by_split,
            path=out_path,
            horizons=horizons,
        )

    fig, axes = plt.subplots(3, 1, figsize=(13, 16))

    for split, portfolio_df in portfolio_frames_by_split.items():
        if portfolio_df.empty:
            continue
        if "horizon" in portfolio_df.columns:
            portfolio_groups = portfolio_df.groupby("horizon", sort=True)
        else:
            portfolio_groups = [("", portfolio_df)]
        for horizon, group in portfolio_groups:
            horizon_label = f":{horizon}" if str(horizon) else ""
            ordered = group.sort_values("datetime")
            datetimes = pd.to_datetime(ordered["datetime"])
            color = _color_for_horizon(str(horizon))
            alpha = _alpha_for_split(split)
            axes[0].plot(
                datetimes,
                ordered["cumulative_benchmark_return"],
                linewidth=2,
                color=color,
                alpha=alpha,
                linestyle=_PORTFOLIO_LINESTYLES["benchmark"],
                label=f"{split}{horizon_label}:benchmark",
            )
            axes[0].plot(
                datetimes,
                ordered["cumulative_top_return"],
                linewidth=2,
                color=color,
                alpha=alpha,
                linestyle=_PORTFOLIO_LINESTYLES["top"],
                label=f"{split}{horizon_label}:top",
            )
            axes[0].plot(
                datetimes,
                ordered["cumulative_top_excess_return"],
                linewidth=2,
                color=color,
                alpha=alpha,
                linestyle=_PORTFOLIO_LINESTYLES["top_excess"],
                label=f"{split}{horizon_label}:top_excess",
            )

            axes[1].plot(
                datetimes,
                ordered["cumulative_top_excess_return"],
                linewidth=2,
                color=color,
                alpha=alpha,
                linestyle=_PORTFOLIO_LINESTYLES["top_excess"],
                label=f"{split}{horizon_label}:top_excess",
            )
            axes[1].plot(
                datetimes,
                ordered["cumulative_spread_return"],
                linewidth=2,
                color=color,
                alpha=alpha,
                linestyle=_PORTFOLIO_LINESTYLES["spread"],
                label=f"{split}{horizon_label}:spread",
            )

    axes[0].axhline(0.0, color="black", linewidth=1.0, alpha=0.4)
    axes[1].axhline(0.0, color="black", linewidth=1.0, alpha=0.4)

    for split, layer_df in layer_returns_by_split.items():
        if layer_df.empty:
            continue
        group_cols = ["layer"]
        if "horizon" in layer_df.columns:
            group_cols = ["horizon", "layer"]
        ordered = layer_df.sort_values(group_cols + ["datetime"])
        for group_key, group in ordered.groupby(group_cols, sort=True):
            if len(group_cols) == 2:
                horizon, layer = group_key
                label = f"{split}:{horizon}:L{layer}"
                color = _layer_color(str(horizon), int(layer))
                linestyle = "-" if _is_primary_split(split) else "--"
            else:
                layer = group_key[0] if isinstance(group_key, tuple) else group_key
                label = f"{split}:L{layer}"
                color = _layer_color("", int(cast(Any, layer)))
                linestyle = "-"
            axes[2].plot(
                pd.to_datetime(group["datetime"]),
                group["cumulative_return"],
                linewidth=1.35,
                color=color,
                alpha=_alpha_for_split(split),
                linestyle=linestyle,
                label=label,
            )

    axes[0].set_title("Portfolio vs Benchmark")
    axes[0].set_xlabel("Datetime")
    axes[0].set_ylabel("Cumulative Return")
    axes[0].grid(True, alpha=0.3)
    _place_legend_outside(axes[0], ncol=6, fontsize=8)

    axes[1].set_title("Excess and Spread Curves")
    axes[1].set_xlabel("Datetime")
    axes[1].set_ylabel("Cumulative Return")
    axes[1].grid(True, alpha=0.3)
    _place_legend_outside(axes[1], ncol=6, fontsize=8)

    axes[2].set_title("Layered Return Curves")
    axes[2].set_xlabel("Datetime")
    axes[2].set_ylabel("Cumulative Return")
    axes[2].grid(True, alpha=0.3)
    _place_legend_outside(axes[2], ncol=8, fontsize=7)

    fig.subplots_adjust(top=0.96, bottom=0.08, hspace=0.82)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(out_path)


def _save_layered_backtest_plot_by_horizon(
    layer_returns_by_split: dict[str, pd.DataFrame],
    portfolio_frames_by_split: dict[str, pd.DataFrame],
    path: Path,
    horizons: list[str],
) -> str:
    """Save layered curves as horizon-faceted panels."""
    n_cols = len(horizons)
    fig, axes = plt.subplots(
        3,
        n_cols,
        figsize=(5.7 * n_cols, 13.5),
        sharex=False,
        sharey="row",
        squeeze=False,
    )

    for col_idx, horizon in enumerate(horizons):
        portfolio_ax = axes[0, col_idx]
        excess_ax = axes[1, col_idx]
        layer_ax = axes[2, col_idx]
        _plot_portfolio_horizon_panel(
            portfolio_ax,
            portfolio_frames_by_split=portfolio_frames_by_split,
            horizon=horizon,
        )
        _plot_excess_horizon_panel(
            excess_ax,
            portfolio_frames_by_split=portfolio_frames_by_split,
            horizon=horizon,
        )
        _plot_layer_horizon_panel(
            layer_ax,
            layer_returns_by_split=layer_returns_by_split,
            horizon=horizon,
        )

        portfolio_ax.set_title(f"{horizon} | Portfolio vs Benchmark")
        excess_ax.set_title(f"{horizon} | Excess and Spread")
        layer_ax.set_title(f"{horizon} | Layered Returns")
        for ax in [portfolio_ax, excess_ax, layer_ax]:
            ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.35)
            ax.grid(True, alpha=0.3)
            ax.set_xlabel("Datetime")
            _format_datetime_axis(ax)
        if col_idx == 0:
            portfolio_ax.set_ylabel("Cumulative Return")
            excess_ax.set_ylabel("Cumulative Return")
            layer_ax.set_ylabel("Cumulative Return")

    _place_legend_outside(axes[0, -1], ncol=2, fontsize=8, x=1.02, y=1.0, loc="upper left")
    _place_legend_outside(axes[1, -1], ncol=2, fontsize=8, x=1.02, y=1.0, loc="upper left")
    _place_legend_outside(axes[2, -1], ncol=2, fontsize=7, x=1.02, y=1.0, loc="upper left")
    fig.subplots_adjust(top=0.94, right=0.82, hspace=0.42, wspace=0.14)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(path)


def _plot_portfolio_horizon_panel(
    ax: plt.Axes,
    *,
    portfolio_frames_by_split: dict[str, pd.DataFrame],
    horizon: str,
) -> None:
    for split, portfolio_df in portfolio_frames_by_split.items():
        group = _filter_horizon(portfolio_df, horizon)
        if group.empty:
            continue
        ordered = group.sort_values("datetime")
        datetimes = pd.to_datetime(ordered["datetime"])
        alpha = _alpha_for_split(split)
        split_style = _linestyle_for_split(split)
        for series_name, column in [
            ("benchmark", "cumulative_benchmark_return"),
            ("top", "cumulative_top_return"),
            ("top_excess", "cumulative_top_excess_return"),
        ]:
            ax.plot(
                datetimes,
                ordered[column],
                linewidth=2,
                color=_PORTFOLIO_COLORS[series_name],
                alpha=alpha,
                linestyle=_combine_linestyle(_PORTFOLIO_LINESTYLES[series_name], split_style),
                label=f"{split}:{series_name}",
            )


def _plot_excess_horizon_panel(
    ax: plt.Axes,
    *,
    portfolio_frames_by_split: dict[str, pd.DataFrame],
    horizon: str,
) -> None:
    for split, portfolio_df in portfolio_frames_by_split.items():
        group = _filter_horizon(portfolio_df, horizon)
        if group.empty:
            continue
        ordered = group.sort_values("datetime")
        datetimes = pd.to_datetime(ordered["datetime"])
        alpha = _alpha_for_split(split)
        split_style = _linestyle_for_split(split)
        for series_name, column in [
            ("top_excess", "cumulative_top_excess_return"),
            ("spread", "cumulative_spread_return"),
        ]:
            ax.plot(
                datetimes,
                ordered[column],
                linewidth=2,
                color=_PORTFOLIO_COLORS[series_name],
                alpha=alpha,
                linestyle=_combine_linestyle(_PORTFOLIO_LINESTYLES[series_name], split_style),
                label=f"{split}:{series_name}",
            )


def _plot_layer_horizon_panel(
    ax: plt.Axes,
    *,
    layer_returns_by_split: dict[str, pd.DataFrame],
    horizon: str,
) -> None:
    for split, layer_df in layer_returns_by_split.items():
        group = _filter_horizon(layer_df, horizon)
        if group.empty:
            continue
        ordered = group.sort_values(["layer", "datetime"])
        for layer, layer_group in ordered.groupby("layer", sort=True):
            ax.plot(
                pd.to_datetime(layer_group["datetime"]),
                layer_group["cumulative_return"],
                linewidth=1.25,
                color=_layer_color(horizon, int(cast(Any, layer))),
                alpha=_alpha_for_split(split),
                linestyle=_linestyle_for_split(split),
                label=f"{split}:L{layer}",
            )


def _collect_plot_horizons(
    portfolio_frames_by_split: dict[str, pd.DataFrame],
    layer_returns_by_split: dict[str, pd.DataFrame],
) -> list[str]:
    horizons: set[str] = set()
    for df in list(portfolio_frames_by_split.values()) + list(layer_returns_by_split.values()):
        if not df.empty and "horizon" in df.columns:
            horizons.update(str(value) for value in df["horizon"].dropna().unique())
    return sorted(horizons, key=_horizon_sort_key)


def _filter_horizon(df: pd.DataFrame, horizon: str) -> pd.DataFrame:
    if df.empty:
        return df
    if "horizon" not in df.columns:
        return df
    return df[df["horizon"].astype(str) == str(horizon)]


def _horizon_sort_key(horizon: str) -> tuple[int, str]:
    value = str(horizon)
    if value.startswith("h") and value[1:].isdigit():
        return int(value[1:]), value
    if value.endswith("m") and value[:-1].isdigit():
        return int(value[:-1]), value
    if value.endswith("d") and value[:-1].isdigit():
        return int(value[:-1]) * 240, value
    return 10_000, value


def _color_for_horizon(horizon: str) -> str:
    horizon = str(horizon)
    if horizon in _HORIZON_COLORS:
        return _HORIZON_COLORS[horizon]
    return _FALLBACK_COLORS[_stable_index(horizon, len(_FALLBACK_COLORS))]


def _alpha_for_split(split: str) -> float:
    return _SPLIT_ALPHA.get(str(split).lower(), 0.8)


def _is_primary_split(split: str) -> bool:
    return str(split).lower() in {"valid", "val", "train"}


def _linestyle_for_split(split: str) -> str:
    return "-" if _is_primary_split(split) else "--"


def _combine_linestyle(series_style: str, split_style: str) -> str:
    if split_style == "--":
        return "--" if series_style in {"-", "--"} else series_style
    return series_style


def _layer_color(horizon: str, layer: int) -> Any:
    cmap = plt.get_cmap("tab20")
    if horizon:
        horizon_offset = _stable_index(horizon, 6)
    else:
        horizon_offset = 0
    layer_offset = max(layer - 1, 0)
    return cmap((horizon_offset * 3 + layer_offset) % cmap.N)


def _stable_index(value: str, modulo: int) -> int:
    if modulo <= 0:
        return 0
    return sum((idx + 1) * ord(char) for idx, char in enumerate(str(value))) % modulo


def _format_datetime_axis(ax: plt.Axes) -> None:
    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.tick_params(axis="x", labelrotation=0)


def _place_legend_outside(
    ax: plt.Axes,
    *,
    ncol: int,
    fontsize: int,
    x: float = 0.5,
    y: float = -0.24,
    loc: str = "upper center",
) -> None:
    ax.legend(
        loc=cast(Any, loc),
        bbox_to_anchor=(x, y),
        ncol=ncol,
        fontsize=fontsize,
        frameon=True,
        columnspacing=1.2,
        handlelength=2.8,
    )


def _save_portfolio_backtest_plot(
    portfolio_frames_by_split: dict[str, pd.DataFrame],
    path: str | Path,
) -> str | None:
    """Save holdings-based portfolio backtest curves for portfolio_v1."""
    non_empty = {split: df for split, df in portfolio_frames_by_split.items() if not df.empty}
    if not non_empty:
        return None

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(11, 12))
    turnover_ax = axes[2]
    cost_ax = turnover_ax.twinx()

    for split, portfolio_df in non_empty.items():
        ordered = portfolio_df.sort_values("datetime").copy()
        datetimes = pd.to_datetime(ordered["datetime"])

        axes[0].plot(
            datetimes,
            ordered["cumulative_benchmark_return"],
            linewidth=2,
            linestyle=":",
            label=f"{split}:universe_baseline",
        )
        if "cumulative_gross_return" in ordered.columns:
            axes[0].plot(
                datetimes,
                ordered["cumulative_gross_return"],
                linewidth=2,
                linestyle="--",
                label=f"{split}:gross_top",
            )
        axes[0].plot(
            datetimes,
            ordered["cumulative_top_return"],
            linewidth=2,
            label=f"{split}:net_top",
        )

        relative_net = ordered.get("cumulative_top_relative_return")
        if relative_net is None:
            relative_net = (1.0 + ordered["cumulative_top_return"].astype(float)) / (
                1.0 + ordered["cumulative_benchmark_return"].astype(float)
            ).clip(lower=1.0e-12) - 1.0
        axes[1].plot(
            datetimes,
            relative_net,
            linewidth=2,
            label=f"{split}:net_vs_baseline",
        )

        relative_gross = ordered.get("cumulative_gross_relative_return")
        if relative_gross is None and "cumulative_gross_return" in ordered.columns:
            relative_gross = (1.0 + ordered["cumulative_gross_return"].astype(float)) / (
                1.0 + ordered["cumulative_benchmark_return"].astype(float)
            ).clip(lower=1.0e-12) - 1.0
        if relative_gross is not None:
            axes[1].plot(
                datetimes,
                relative_gross,
                linewidth=2,
                linestyle="--",
                label=f"{split}:gross_vs_baseline",
            )

        turnover_20d = (
            ordered["top_turnover"].astype(float).rolling(window=20, min_periods=1).mean()
        )
        cost_drag_20d = (
            ordered["cost_drag"].astype(float).mul(10000.0).rolling(window=20, min_periods=1).mean()
        )
        turnover_ax.plot(
            datetimes,
            turnover_20d,
            linewidth=2,
            label=f"{split}:turnover_20d",
        )
        cost_ax.plot(
            datetimes,
            cost_drag_20d,
            linewidth=2,
            linestyle="--",
            label=f"{split}:cost_drag_20d_bps",
        )

    axes[0].axhline(0.0, color="black", linewidth=1.0, alpha=0.4)
    axes[1].axhline(0.0, color="black", linewidth=1.0, alpha=0.4)

    axes[0].set_title("Net vs Gross vs Universe Baseline")
    axes[0].set_xlabel("Datetime")
    axes[0].set_ylabel("Cumulative Return")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(ncol=2)

    axes[1].set_title("Relative Return vs Universe Baseline")
    axes[1].set_xlabel("Datetime")
    axes[1].set_ylabel("Relative Return")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(ncol=2)

    turnover_ax.set_title("20D Avg Turnover and Cost Drag")
    turnover_ax.set_xlabel("Datetime")
    turnover_ax.set_ylabel("Turnover")
    turnover_ax.grid(True, alpha=0.3)
    cost_ax.set_ylabel("Cost Drag (bps)")
    turnover_handles, turnover_labels = turnover_ax.get_legend_handles_labels()
    cost_handles, cost_labels = cost_ax.get_legend_handles_labels()
    turnover_ax.legend(turnover_handles + cost_handles, turnover_labels + cost_labels, ncol=2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)


def _save_portfolio_with_layers_plot(
    portfolio_frames_by_split: dict[str, pd.DataFrame],
    layer_returns_by_split: dict[str, pd.DataFrame],
    path: str | Path,
) -> str | None:
    """Save portfolio diagnostics together with layered return curves."""
    non_empty_portfolio = {
        split: df for split, df in portfolio_frames_by_split.items() if not df.empty
    }
    if not non_empty_portfolio:
        return None

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(11, 13))

    for split, portfolio_df in non_empty_portfolio.items():
        ordered = portfolio_df.sort_values("datetime").copy()
        datetimes = pd.to_datetime(ordered["datetime"])

        axes[0].plot(
            datetimes,
            ordered["cumulative_benchmark_return"],
            linewidth=2,
            linestyle=":",
            label=f"{split}:universe_baseline",
        )
        if "cumulative_gross_return" in ordered.columns:
            axes[0].plot(
                datetimes,
                ordered["cumulative_gross_return"],
                linewidth=2,
                linestyle="--",
                label=f"{split}:gross_top",
            )
        axes[0].plot(
            datetimes,
            ordered["cumulative_top_return"],
            linewidth=2,
            label=f"{split}:net_top",
        )

        relative_net = ordered.get("cumulative_top_relative_return")
        if relative_net is None:
            relative_net = (1.0 + ordered["cumulative_top_return"].astype(float)) / (
                1.0 + ordered["cumulative_benchmark_return"].astype(float)
            ).clip(lower=1.0e-12) - 1.0
        axes[1].plot(
            datetimes,
            relative_net,
            linewidth=2,
            label=f"{split}:net_vs_baseline",
        )

        relative_gross = ordered.get("cumulative_gross_relative_return")
        if relative_gross is None and "cumulative_gross_return" in ordered.columns:
            relative_gross = (1.0 + ordered["cumulative_gross_return"].astype(float)) / (
                1.0 + ordered["cumulative_benchmark_return"].astype(float)
            ).clip(lower=1.0e-12) - 1.0
        if relative_gross is not None:
            axes[1].plot(
                datetimes,
                relative_gross,
                linewidth=2,
                linestyle="--",
                label=f"{split}:gross_vs_baseline",
            )

    axes[0].axhline(0.0, color="black", linewidth=1.0, alpha=0.4)
    axes[1].axhline(0.0, color="black", linewidth=1.0, alpha=0.4)

    for split, layer_df in layer_returns_by_split.items():
        if layer_df.empty:
            continue
        ordered = layer_df.sort_values(["layer", "datetime"])
        for layer, group in ordered.groupby("layer", sort=True):
            axes[2].plot(
                pd.to_datetime(group["datetime"]),
                group["cumulative_return"],
                linewidth=1.5,
                alpha=0.7,
                label=f"{split}:L{layer}",
            )

    axes[0].set_title("Net vs Gross vs Universe Baseline")
    axes[0].set_xlabel("Datetime")
    axes[0].set_ylabel("Cumulative Return")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(ncol=2)

    axes[1].set_title("Relative Return vs Universe Baseline")
    axes[1].set_xlabel("Datetime")
    axes[1].set_ylabel("Relative Return")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(ncol=2)

    axes[2].set_title("Layered Return Curves")
    axes[2].set_xlabel("Datetime")
    axes[2].set_ylabel("Cumulative Return")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(ncol=3, fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)


def save_impact_cost_sensitivity_plot(
    sensitivity_data: pd.DataFrame | list[dict[str, Any]],
    path: str | Path,
    *,
    capacity_summary: dict[str, Any] | None = None,
) -> str | None:
    """Plot performance, costs, drawdown, and participation vs capital scale."""
    if isinstance(sensitivity_data, list):
        df = pd.DataFrame(sensitivity_data)
    else:
        df = sensitivity_data.copy()
    if df.empty:
        return None

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = df.sort_values("capital_multiplier")
    x = df["capital_multiplier"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Capital Scale & Impact Cost Sensitivity Analysis", fontsize=14, y=0.98)

    # Panel 1: Returns vs Capital Multiplier
    ax1 = axes[0, 0]
    if "annualized_return" in df.columns:
        ax1.plot(x, df["annualized_return"], marker="o", label="Annualized Return", color="#1f77b4")
    if "net_return" in df.columns:
        ax1.plot(
            x, df["net_return"], marker="s", linestyle="--", label="Net Return", color="#2ca02c"
        )
    ax1.set_title("Return vs Capital Scale")
    ax1.set_xlabel("Capital Multiplier")
    ax1.set_ylabel("Return")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Panel 2: Costs vs Capital Multiplier
    ax2 = axes[0, 1]
    if "total_cost" in df.columns:
        ax2.plot(x, df["total_cost"], marker="o", label="Total Cost", color="#d62728")
    if "impact_cost" in df.columns:
        ax2.plot(
            x, df["impact_cost"], marker="^", linestyle="--", label="Impact Cost", color="#ff7f0e"
        )
    ax2.set_title("Trading & Impact Cost")
    ax2.set_xlabel("Capital Multiplier")
    ax2.set_ylabel("Cost Amount")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Panel 3: Max Drawdown vs Capital Multiplier
    ax3 = axes[1, 0]
    if "max_drawdown" in df.columns:
        ax3.plot(x, df["max_drawdown"], marker="o", label="Max Drawdown", color="#9467bd")
    ax3.set_title("Max Drawdown vs Capital Scale")
    ax3.set_xlabel("Capital Multiplier")
    ax3.set_ylabel("Max Drawdown")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # Panel 4: Max Participation Rate & Max Impact Bps
    ax4 = axes[1, 1]
    if "max_participation_rate" in df.columns:
        ax4.plot(
            x,
            df["max_participation_rate"] * 100.0,
            marker="o",
            label="Max Participation Rate (%)",
            color="#17becf",
        )
        if capacity_summary and "constraints" in capacity_summary:
            max_p = capacity_summary["constraints"].get("max_participation_rate")
            if max_p is not None:
                ax4.axhline(
                    max_p * 100.0,
                    color="#17becf",
                    linestyle=":",
                    alpha=0.7,
                    label=f"Limit ({max_p * 100:.1f}%)",
                )
    ax4.set_title("Max Participation Rate (%)")
    ax4.set_xlabel("Capital Multiplier")
    ax4.set_ylabel("Participation Rate (%)")
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    if capacity_summary and "max_capital_multiplier" in capacity_summary:
        max_mult = capacity_summary["max_capital_multiplier"]
        for ax in axes.flat:
            ax.axvline(
                max_mult,
                color="red",
                linestyle="--",
                alpha=0.6,
                label=(
                    "Capacity Estimate"
                    if capacity_summary.get("is_constrained")
                    else "Tested Lower Bound"
                )
                if ax == ax1
                else "",
            )
        ax1.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return str(out_path)
