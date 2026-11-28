"""Batch runner for factor real-performance and optional reference comparison."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd

from ...config_tree import apply_root_defaults, root_default_help
from ..expr.evaluator import (
    QlibExpressionEvaluator,
    evaluate_factor,
    resolve_factor_spec_execution_context,
)
from ..expr.execution_plan import build_execution_plan
from ..expr.source_profiles import SourceProfileRef
from ..library import default_factor_root, load_factor_library
from ..specs import FactorPerformanceRecord, FactorRunSpec
from .layered import run_factor_layered_backtest
from .performance import build_factor_performance_row
from .reports import write_factor_performance_report

DEFAULT_SOURCE_WINDOW = ("source_2016_2020", "2016-01-01", "2020-12-31", "2021-01-08")
DEFAULT_TEST_WINDOW = ("default_test_2024_2025", "2024-01-01", "2025-12-31", "2025-12-31")


@dataclass(frozen=True)
class FactorCompareWindow:
    name: str
    start_time: str
    end_time: str
    execution_end_time: str

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "execution_end_time": self.execution_end_time,
        }


def run_factor_reference_compare(
    *,
    library_path: str | Path,
    execution_panel_path: str | Path,
    provider_uri: str,
    market: str = "csi300",
    windows: list[FactorCompareWindow] | None = None,
    output_root: str | Path | None = None,
    cache_root: str | Path | None = None,
    run_name: str = "factor_reference_compare",
    max_factors: int | None = None,
    include_negative: bool = False,
    layers: int = 10,
    top_k: int = 1,
    trade_delay: int = 1,
    tradability_filter: dict[str, Any] | None = None,
    target_col: str = "label_1d",
    split_col: str = "split",
    source_profile: SourceProfileRef | None = None,
    qlib_evaluator: QlibExpressionEvaluator | None = None,
) -> dict[str, Any]:
    """Run supported factors through layered diagnostics and write comparison reports."""
    resolved_windows = windows or [FactorCompareWindow(*DEFAULT_SOURCE_WINDOW)]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_root is None:
        output_root = default_factor_root() / "runs" / "reference_compare"
    if cache_root is None:
        cache_root = default_factor_root() / "cache" / "expressions"
    run_dir = Path(output_root) / run_name / timestamp
    metrics_dir = run_dir / "metrics"
    factor_dir = run_dir / "factors"
    manifest_dir = run_dir / "manifests"
    for path in [metrics_dir, factor_dir, manifest_dir]:
        path.mkdir(parents=True, exist_ok=True)

    specs, library_report = load_factor_library(library_path)
    if max_factors is not None:
        specs = specs[: int(max_factors)]

    execution_all = _read_execution_panel(
        execution_panel_path, target_col=target_col, split_col=split_col
    )
    records: list[FactorPerformanceRecord] = []
    status_rows: list[dict[str, Any]] = []
    used_profiles: dict[tuple[str, str, str], dict[str, Any]] = {}
    signs = [1.0, -1.0] if include_negative else [1.0]

    for window in resolved_windows:
        run_spec = FactorRunSpec(
            provider_uri=str(provider_uri),
            market=str(market),
            start_time=window.start_time,
            end_time=window.end_time,
            freq="day",
            region="cn",
        )
        execution = _slice_execution_panel(execution_all, window)
        for spec in specs:
            context = resolve_factor_spec_execution_context(spec, source_profile=source_profile)
            execution_plan = build_execution_plan(
                spec.expression,
                expression_language=context.expression_language,
                source_profile=context.source_profile,
            )
            _record_used_source_profile(used_profiles, execution_plan.to_dict())
            if execution_plan.evaluation_status != "ready":
                status = execution_plan.evaluation_reason_code or "expression_not_evaluable"
                records.append(
                    build_factor_performance_row(
                        spec,
                        window_name=window.name,
                        factor_sign=1.0,
                        support_status=status,
                        extra={"error": execution_plan.evaluation_reason_detail},
                    )
                )
                status_rows.append(
                    _status_row(spec, window, status, execution_plan.evaluation_reason_detail)
                )
                continue

            eval_result = evaluate_factor(
                spec,
                run_spec,
                source_profile=context.source_profile,
                qlib_evaluator=qlib_evaluator,
                cache_dir=cache_root,
            )
            if eval_result.status != "success" or eval_result.panel is None:
                records.append(
                    build_factor_performance_row(
                        spec,
                        window_name=window.name,
                        factor_sign=1.0,
                        support_status=eval_result.status,
                        extra={"error": eval_result.error},
                    )
                )
                status_rows.append(_status_row(spec, window, eval_result.status, eval_result.error))
                continue

            # The guard above already ensured panel is not None, but PyCharm won't
            # narrow through the compound ``or`` condition; bind a non-None local.
            panel = cast(pd.DataFrame, eval_result.panel)
            factor_path = factor_dir / f"{window.name}_{spec.factor_id}_factor_panel.parquet"
            panel.to_parquet(factor_path, index=False)
            for factor_sign in signs:
                try:
                    layered = run_factor_layered_backtest(
                        panel,
                        execution,
                        factor_sign=factor_sign,
                        horizon="1d",
                        target_col=target_col,
                        split_col=split_col,
                        preprocess={
                            "winsorize": True,
                            "winsorize_lower": 0.01,
                            "winsorize_upper": 0.99,
                            "standardize": True,
                            "method": "cross_section_zscore",
                        },
                        model_name=spec.factor_name + ("__neg" if factor_sign < 0 else ""),
                        run_id=f"{timestamp}_{window.name}_{spec.factor_id}",
                        layers=layers,
                        top_k=top_k,
                        long_only=True,
                        trade_delay=int(trade_delay),
                        tradability_filter=tradability_filter,
                    )
                    records.append(
                        build_factor_performance_row(
                            spec,
                            window_name=window.name,
                            factor_sign=factor_sign,
                            support_status="success",
                            layered_result=layered,
                            extra={
                                "factor_panel_path": str(factor_path),
                                "cache_key": eval_result.stats.get("cache_key"),
                            },
                        )
                    )
                    status_rows.append(_status_row(spec, window, "success", None))
                except Exception as exc:
                    records.append(
                        build_factor_performance_row(
                            spec,
                            window_name=window.name,
                            factor_sign=factor_sign,
                            support_status="layered_error",
                            extra={"error": repr(exc), "factor_panel_path": str(factor_path)},
                        )
                    )
                    status_rows.append(_status_row(spec, window, "layered_error", repr(exc)))

    report_paths = write_factor_performance_report(
        records,
        metrics_dir,
        correlation_group_cols=["window_name", "factor_sign"],
    )
    status_path = metrics_dir / "factor_run_status.csv"
    pd.DataFrame(status_rows).to_csv(status_path, index=False)
    manifest = {
        "run_dir": str(run_dir),
        "library_path": str(Path(library_path).resolve()),
        "execution_panel_path": str(Path(execution_panel_path).resolve()),
        "provider_uri": str(provider_uri),
        "market": str(market),
        "windows": [window.to_dict() for window in resolved_windows],
        "max_factors": max_factors,
        "include_negative": include_negative,
        "layers": layers,
        "top_k": top_k,
        "trade_delay": trade_delay,
        "tradability_filter": tradability_filter,
        "cache_root": str(cache_root),
        "source_profiles": _serialize_used_source_profiles(used_profiles),
        "library_report": library_report.to_dict(),
        "report_paths": {**report_paths, "status_path": str(status_path)},
    }
    manifest_path = manifest_dir / "reference_compare_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path)}


def _record_used_source_profile(
    collected: dict[tuple[str, str, str], dict[str, Any]],
    execution_plan: dict[str, Any],
) -> None:
    """Accumulate selected profile provenance from an evaluated plan."""
    name = execution_plan.get("source_profile")
    version = execution_plan.get("source_profile_version")
    fingerprint = execution_plan.get("source_profile_fingerprint")
    if not name or not version or not fingerprint:
        return
    key = (str(name), str(version), str(fingerprint))
    current = collected.setdefault(
        key,
        {
            "name": key[0],
            "version": key[1],
            "fingerprint": key[2],
            "applied_mappings": set(),
        },
    )
    current["applied_mappings"].update(execution_plan.get("source_profile_mappings", []))


def _serialize_used_source_profiles(
    collected: dict[tuple[str, str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return deterministic JSON-ready profile provenance for a run manifest."""
    return [
        {
            "name": item["name"],
            "version": item["version"],
            "fingerprint": item["fingerprint"],
            "applied_mappings": sorted(item["applied_mappings"]),
        }
        for _, item in sorted(collected.items())
    ]


def _read_execution_panel(
    execution_panel_path: str | Path,
    *,
    target_col: str,
    split_col: str,
) -> pd.DataFrame:
    base_cols = [
        "datetime",
        "instrument",
        "open",
        "close",
        "volume",
        "amount",
        target_col,
        split_col,
        "is_suspended_flag",
        "is_st_flag",
        "is_limit_up_flag",
        "is_limit_down_flag",
        "is_limit_up_down_flag",
    ]
    import pyarrow.parquet as pq

    schema_cols = pq.ParquetFile(execution_panel_path).schema.names
    cols = [col for col in base_cols if col in schema_cols]
    out = pd.read_parquet(execution_panel_path, columns=cols)
    out["datetime"] = pd.to_datetime(out["datetime"])
    return out


def _slice_execution_panel(
    execution_df: pd.DataFrame,
    window: FactorCompareWindow,
) -> pd.DataFrame:
    return execution_df[
        (execution_df["datetime"] >= pd.Timestamp(window.start_time))
        & (execution_df["datetime"] <= pd.Timestamp(window.execution_end_time))
    ].copy()


def _status_row(
    spec,
    window: FactorCompareWindow,
    status: str,
    error: str | None,
) -> dict[str, Any]:
    return {
        "factor_id": spec.factor_id,
        "factor_name": spec.factor_name,
        "window_name": window.name,
        "status": status,
        "error": error,
    }


# A factor-library CSV exported by a factor-mining loop; pass --library-path for any other.
_LIBRARY = ("factors", "factor_library.csv")
_EXECUTION_PANEL = ("features", "alpha158_csi300_portfolio_v1.parquet")
_PROVIDER_URI = ("qlib_data", "cn_data")
_OUTPUT_ROOT = ("factors", "runs", "reference_compare")
_CACHE_ROOT = ("factors", "cache", "expressions")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run factor real-vs-reference comparison.")
    parser.add_argument("--library-path", default=None, help=root_default_help(*_LIBRARY))
    parser.add_argument(
        "--execution-panel-path", default=None, help=root_default_help(*_EXECUTION_PANEL)
    )
    parser.add_argument("--provider-uri", default=None, help=root_default_help(*_PROVIDER_URI))
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--output-root", default=None, help=root_default_help(*_OUTPUT_ROOT))
    parser.add_argument("--cache-root", default=None, help=root_default_help(*_CACHE_ROOT))
    parser.add_argument("--run-name", default="factor_reference_compare")
    parser.add_argument("--max-factors", type=int, default=None)
    parser.add_argument("--include-negative", action="store_true")
    parser.add_argument("--include-default-test", action="store_true")
    parser.add_argument(
        "--window",
        action="append",
        default=None,
        help=(
            "Custom evaluation window as name,start_time,end_time,execution_end_time. "
            "May be supplied multiple times; when present, default windows are skipped."
        ),
    )
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--trade-delay", type=int, default=1)
    parser.add_argument("--enable-tradability-filter", action="store_true")
    parser.add_argument("--drop-st", action="store_true")
    return apply_root_defaults(
        parser,
        parser.parse_args(),
        {
            "--library-path": _LIBRARY,
            "--execution-panel-path": _EXECUTION_PANEL,
            "--provider-uri": _PROVIDER_URI,
            "--output-root": _OUTPUT_ROOT,
            "--cache-root": _CACHE_ROOT,
        },
    )


def main() -> None:
    args = _parse_args()
    windows = _resolve_cli_windows(args)
    result = run_factor_reference_compare(
        library_path=args.library_path,
        execution_panel_path=args.execution_panel_path,
        provider_uri=args.provider_uri,
        market=args.market,
        windows=windows,
        output_root=args.output_root,
        cache_root=args.cache_root,
        run_name=args.run_name,
        max_factors=args.max_factors,
        include_negative=args.include_negative,
        layers=args.layers,
        top_k=args.top_k,
        trade_delay=args.trade_delay,
        tradability_filter={
            "enabled": bool(args.enable_tradability_filter),
            "drop_st": bool(args.drop_st),
        },
    )
    print(json.dumps(result["report_paths"], ensure_ascii=False, indent=2))
    print(f"Manifest: {result['manifest_path']}")


def _resolve_cli_windows(args: argparse.Namespace) -> list[FactorCompareWindow]:
    if args.window:
        return [_parse_window_arg(value) for value in args.window]
    windows = [FactorCompareWindow(*DEFAULT_SOURCE_WINDOW)]
    if args.include_default_test:
        windows.append(FactorCompareWindow(*DEFAULT_TEST_WINDOW))
    return windows


def _parse_window_arg(value: str) -> FactorCompareWindow:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4 or any(not part for part in parts):
        raise argparse.ArgumentTypeError(
            "--window must be formatted as name,start_time,end_time,execution_end_time"
        )
    return FactorCompareWindow(
        name=parts[0],
        start_time=parts[1],
        end_time=parts[2],
        execution_end_time=parts[3],
    )


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_SOURCE_WINDOW",
    "DEFAULT_TEST_WINDOW",
    "FactorCompareWindow",
    "run_factor_reference_compare",
]
