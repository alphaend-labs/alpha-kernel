"""Validate local execution-panel labels against qlib label expressions."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...config_tree import apply_root_defaults, environment_root_path, root_default_help
from ..expr.evaluator import QlibExpressionEvaluator, evaluate_factor_expression
from ..library import default_factor_root
from ..specs import FactorRunSpec

DEFAULT_QLIB_LABEL_EXPRESSION = "Ref($close, -2) / Ref($close, -1) - 1"


def run_label_alignment_check(
    *,
    execution_panel_path: str | Path,
    provider_uri: str | None = None,
    market: str = "csi300",
    start_date: str = "2022-01-01",
    end_date: str = "2025-12-26",
    label_col: str = "label_1d",
    qlib_expression: str = DEFAULT_QLIB_LABEL_EXPRESSION,
    freq: str = "day",
    region: str = "cn",
    output_root: str | Path | None = None,
    run_name: str = "label_alignment_check",
    cache_dir: str | Path | None = None,
    qlib_evaluator: QlibExpressionEvaluator | None = None,
) -> dict[str, Any]:
    """Compare one local label column with a qlib expression point by point."""
    if provider_uri is None:
        provider_uri = str(environment_root_path("qlib_data", "cn_data", what="provider_uri"))
    output_root = (
        Path(output_root)
        if output_root is not None
        else default_factor_root() / "runs" / "label_checks"
    )
    run_dir = output_root / run_name / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    local = _read_local_label_panel(
        execution_panel_path,
        label_col=label_col,
        start_date=start_date,
        end_date=end_date,
    )
    run_spec = FactorRunSpec(
        provider_uri=str(provider_uri),
        market=str(market),
        start_time=str(start_date),
        end_time=str(end_date),
        freq=str(freq),
        region=str(region),
    )
    qlib = _evaluate_qlib_label(
        qlib_expression,
        run_spec,
        cache_dir=cache_dir,
        qlib_evaluator=qlib_evaluator,
    )
    comparison = local.merge(
        qlib, on=["datetime", "instrument"], how="inner", validate="one_to_one"
    )
    if comparison.empty:
        raise ValueError("Local labels and qlib labels have no overlapping keys.")

    comparison["local_label"] = pd.to_numeric(comparison["local_label"], errors="coerce")
    comparison["qlib_label"] = pd.to_numeric(comparison["qlib_label"], errors="coerce")
    comparison["diff"] = comparison["local_label"] - comparison["qlib_label"]
    comparison["abs_diff"] = comparison["diff"].abs()
    valid = comparison[["local_label", "qlib_label"]].dropna()

    summary = _build_summary(
        local=local,
        qlib=qlib,
        comparison=comparison,
        valid=valid,
        label_col=label_col,
        qlib_expression=qlib_expression,
        run_spec=run_spec,
    )
    comparison_path = run_dir / "label_alignment_points.parquet"
    summary_path = run_dir / "label_alignment_summary.json"
    csv_path = run_dir / "label_alignment_summary.csv"
    comparison.to_parquet(comparison_path, index=False)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(csv_path, index=False)

    return {
        "run_dir": str(run_dir),
        "comparison_path": str(comparison_path),
        "summary_path": str(summary_path),
        "summary_csv_path": str(csv_path),
        "summary": summary,
    }


def _read_local_label_panel(
    execution_panel_path: str | Path,
    *,
    label_col: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    path = Path(execution_panel_path)
    if not path.is_file():
        raise ValueError(f"Execution panel does not exist: {path}")
    panel = pd.read_parquet(path, columns=["datetime", "instrument", label_col])
    panel["datetime"] = pd.to_datetime(panel["datetime"])
    panel["instrument"] = panel["instrument"].astype(str).str.strip()
    panel = panel[
        (panel["datetime"] >= pd.Timestamp(start_date))
        & (panel["datetime"] <= pd.Timestamp(end_date))
    ].copy()
    if panel.empty:
        raise ValueError("Execution panel has no rows in the requested date range.")
    if panel.duplicated(subset=["datetime", "instrument"], keep=False).any():
        raise ValueError("Execution panel contains duplicate (datetime, instrument) rows.")
    return panel.rename(columns={label_col: "local_label"}).sort_values(["datetime", "instrument"])


def _evaluate_qlib_label(
    expression: str,
    run_spec: FactorRunSpec,
    *,
    cache_dir: str | Path | None,
    qlib_evaluator: QlibExpressionEvaluator | None,
) -> pd.DataFrame:
    # Labels are deliberately Qlib-native formulas (for example ``Ref``), so
    # they use the trusted Qlib source-language boundary while still sharing
    # the public evaluator's cache, panel normalization, and readiness gate.
    value_df = evaluate_factor_expression(
        expression,
        run_spec,
        expression_language="qlib",
        qlib_evaluator=qlib_evaluator,
        cache_dir=cache_dir,
    )
    required = ["datetime", "instrument", "value"]
    missing = [col for col in required if col not in value_df.columns]
    if missing:
        raise ValueError(f"Qlib label frame missing required columns: {missing}")
    out = value_df[required].copy()
    out["datetime"] = pd.to_datetime(out["datetime"])
    out["instrument"] = out["instrument"].astype(str).str.strip()
    if out.duplicated(subset=["datetime", "instrument"], keep=False).any():
        raise ValueError("Qlib label frame contains duplicate (datetime, instrument) rows.")
    return out.rename(columns={"value": "qlib_label"}).sort_values(["datetime", "instrument"])


def _build_summary(
    *,
    local: pd.DataFrame,
    qlib: pd.DataFrame,
    comparison: pd.DataFrame,
    valid: pd.DataFrame,
    label_col: str,
    qlib_expression: str,
    run_spec: FactorRunSpec,
) -> dict[str, Any]:
    local_keys = set(zip(local["datetime"], local["instrument"], strict=False))
    qlib_keys = set(zip(qlib["datetime"], qlib["instrument"], strict=False))
    valid_diff = comparison.loc[valid.index, "diff"] if not valid.empty else pd.Series(dtype=float)
    valid_abs_diff = (
        comparison.loc[valid.index, "abs_diff"] if not valid.empty else pd.Series(dtype=float)
    )
    return {
        "label_col": str(label_col),
        "qlib_expression": str(qlib_expression),
        "run_spec": run_spec.to_dict(),
        "local_rows": int(len(local)),
        "qlib_rows": int(len(qlib)),
        "overlap_rows": int(len(comparison)),
        "valid_pairs": int(len(valid)),
        "local_only_keys": int(len(local_keys - qlib_keys)),
        "qlib_only_keys": int(len(qlib_keys - local_keys)),
        "local_missing_in_overlap": int(comparison["local_label"].isna().sum()),
        "qlib_missing_in_overlap": int(comparison["qlib_label"].isna().sum()),
        "pearson": _corr(valid, "pearson"),
        "spearman": _corr(valid, "spearman"),
        "mean_diff": _safe_float(valid_diff.mean()),
        "mean_abs_diff": _safe_float(valid_abs_diff.mean()),
        "max_abs_diff": _safe_float(valid_abs_diff.max()),
        "p99_abs_diff": _safe_float(valid_abs_diff.quantile(0.99)),
        "allclose_1e-12_ratio": _allclose_ratio(valid, atol=1e-12),
        "allclose_1e-8_ratio": _allclose_ratio(valid, atol=1e-8),
    }


def _corr(valid: pd.DataFrame, method: str) -> float | None:
    if len(valid) < 2:
        return None
    if (
        valid["local_label"].nunique(dropna=True) < 2
        or valid["qlib_label"].nunique(dropna=True) < 2
    ):
        return None
    value = valid["local_label"].corr(valid["qlib_label"], method=method)
    return _safe_float(value)


def _allclose_ratio(valid: pd.DataFrame, *, atol: float) -> float | None:
    if valid.empty:
        return None
    matched = np.isclose(
        valid["local_label"].to_numpy(dtype=np.float64),
        valid["qlib_label"].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=atol,
    )
    return float(np.mean(matched))


def _safe_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


_EXECUTION_PANEL = ("features", "alpha158_csi300_portfolio_v1.parquet")
_PROVIDER_URI = ("qlib_data", "cn_data")
_OUTPUT_ROOT = ("factors", "runs", "label_checks")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare local panel labels against qlib labels.")
    parser.add_argument(
        "--execution-panel-path", default=None, help=root_default_help(*_EXECUTION_PANEL)
    )
    parser.add_argument("--provider-uri", default=None, help=root_default_help(*_PROVIDER_URI))
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--start-date", default="2022-01-01")
    parser.add_argument("--end-date", default="2025-12-26")
    parser.add_argument("--label-col", default="label_1d")
    parser.add_argument("--qlib-expression", default=DEFAULT_QLIB_LABEL_EXPRESSION)
    parser.add_argument("--freq", default="day")
    parser.add_argument("--region", default="cn")
    parser.add_argument("--output-root", default=None, help=root_default_help(*_OUTPUT_ROOT))
    parser.add_argument("--run-name", default="label_alignment_check")
    parser.add_argument("--cache-dir", default=None)
    return apply_root_defaults(
        parser,
        parser.parse_args(),
        {
            "--execution-panel-path": _EXECUTION_PANEL,
            "--provider-uri": _PROVIDER_URI,
            "--output-root": _OUTPUT_ROOT,
        },
    )


def main() -> None:
    args = _parse_args()
    result = run_label_alignment_check(
        execution_panel_path=args.execution_panel_path,
        provider_uri=args.provider_uri,
        market=args.market,
        start_date=args.start_date,
        end_date=args.end_date,
        label_col=args.label_col,
        qlib_expression=args.qlib_expression,
        freq=args.freq,
        region=args.region,
        output_root=args.output_root,
        run_name=args.run_name,
        cache_dir=args.cache_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


__all__ = ["DEFAULT_QLIB_LABEL_EXPRESSION", "run_label_alignment_check"]
