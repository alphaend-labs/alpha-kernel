"""Reconcile factor_kernel's cross-sectional neutralization against an independent OLS.

SPEC-0007 requires a real-data, point-by-point comparison before the numerics count
as a contract. This script takes a daily signal panel (``datetime, instrument,
factor_value`` -- the alpha150 runner / alpha-loop prediction format -- or an eval
prediction frame with ``pred``), a point-in-time exposure panel and a label source,
then checks three things on exactly the same rows:

1. ``neutralize_factor_panel`` (long API) and ``neutralize_factor_matrix`` (wide API)
   agree with each other and with a from-scratch OLS written here with no shared
   helpers: explicit design ``[1, industry dummies (K-1), zscore(log cap)]`` solved
   through the normal equations with a pseudo-inverse. A second independent design,
   one dummy per industry without intercept (the form used by the 10-13 ad-hoc
   experiment), spans the same column space and must give the same residual.
2. ``evaluate_neutralization`` reports the same raw / neutralized IC and RankIC as an
   independent per-date ``scipy.stats`` computation on the common finite sample.
3. The residual is orthogonal to every design column on every date.

Example::

    uv run python scripts/reconcile_factor_neutralization.py \\
        --signal <run_dir>/predictions/test_predictions.parquet \\
        --exposure-panel <exposure_panel>.parquet \\
        --label-panel $ALPHA_KERNEL_DATA_ROOT/features/<feature_panel>.parquet \\
        --target-col label_1d --out <output>.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages" / "model-bench" / "src"))

from factor_kernel.factors import (  # noqa: E402
    NeutralizationExposure,
    NeutralizationSpec,
    evaluate_neutralization,
    neutralize_factor_matrix,
    neutralize_factor_panel,
)

KEYS = ["datetime", "instrument"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--signal", type=Path, required=True, help="parquet with the daily signal")
    parser.add_argument(
        "--signal-col",
        default=None,
        help="signal column (default: factor_value if present, else pred)",
    )
    parser.add_argument("--exposure-panel", type=Path, required=True)
    parser.add_argument("--industry-col", default="industry")
    parser.add_argument("--market-cap-col", default="market_cap")
    parser.add_argument(
        "--label-panel",
        type=Path,
        default=None,
        help="parquet with datetime, instrument, --target-col (default: the signal file itself)",
    )
    parser.add_argument("--target-col", default="label_1d")
    parser.add_argument("--min-observations", type=int, default=30)
    parser.add_argument("--min-residual-dof", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _read_signal(path: Path, column: str | None) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if column is None:
        column = "factor_value" if "factor_value" in frame.columns else "pred"
    if "horizon" in frame.columns and frame["horizon"].nunique() > 1:
        raise SystemExit("Signal has several horizons; pass a single-horizon file.")
    out = frame[KEYS].copy()
    out["datetime"] = pd.to_datetime(out["datetime"])
    out["instrument"] = out["instrument"].astype(str).str.strip()
    out["factor_value"] = pd.to_numeric(frame[column], errors="coerce").to_numpy()
    if out.duplicated(KEYS).any():
        raise SystemExit("Signal has duplicate (datetime, instrument) keys.")
    return out.sort_values(KEYS).reset_index(drop=True)


def _read_labels(path: Path, target_col: str, dates: pd.Series) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=[*KEYS, target_col])
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["instrument"] = frame["instrument"].astype(str).str.strip()
    frame = frame[frame["datetime"].between(dates.min(), dates.max())]
    return frame.drop_duplicates(KEYS).reset_index(drop=True)


def independent_residuals(
    merged: pd.DataFrame, *, industry_col: str, cap_col: str, min_obs: int, min_dof: int
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """From-scratch daily OLS with two equivalent designs; NaN where the kernel must refuse."""
    n = len(merged)
    resid_a = np.full(n, np.nan)
    resid_b = np.full(n, np.nan)
    max_moment = 0.0
    refused_dates = 0
    for _, idx in merged.groupby("datetime", sort=True).indices.items():
        idx = np.asarray(idx)
        y = merged["factor_value"].to_numpy(dtype=float)[idx]
        ind = merged[industry_col].to_numpy(dtype=object)[idx]
        cap = merged[cap_col].to_numpy(dtype=float)[idx]
        ok = np.isfinite(y) & np.isfinite(cap) & (cap > 0) & pd.notna(ind) & (ind != "")
        if ok.sum() == 0:
            continue
        y, ind, cap, rows = y[ok], ind[ok], cap[ok], idx[ok]
        levels = sorted(set(ind.tolist()))
        log_cap = np.log(cap)
        std = log_cap.std()
        z = (log_cap - log_cap.mean()) / std if std > 1e-12 else None
        # Design A: kernel form -- intercept, K-1 dummies, standardised log cap.
        cols_a = [np.ones(len(y))] + [(ind == level).astype(float) for level in levels[1:]]
        if z is not None:
            cols_a.append(z)
        x_a = np.column_stack(cols_a)
        rank = np.linalg.matrix_rank(x_a)
        if len(y) < min_obs or len(y) - rank < min_dof:
            refused_dates += 1
            continue
        beta_a = np.linalg.pinv(x_a.T @ x_a) @ x_a.T @ y  # normal equations, no lstsq
        r_a = y - x_a @ beta_a
        # Design B: one dummy per industry, no intercept, raw log cap (same span).
        cols_b = [(ind == level).astype(float) for level in levels]
        if z is not None:
            cols_b.append(log_cap)
        x_b = np.column_stack(cols_b)
        beta_b, *_ = np.linalg.lstsq(x_b, y, rcond=None)
        r_b = y - x_b @ beta_b
        resid_a[rows] = r_a
        resid_b[rows] = r_b
        scale = max(np.linalg.norm(x_a) * np.linalg.norm(r_a), 1e-12)
        max_moment = max(max_moment, float(np.max(np.abs(x_a.T @ r_a)) / scale))
    return resid_a, resid_b, {"refused_dates": refused_dates, "max_abs_moment": max_moment}


def independent_ic(frame: pd.DataFrame, raw: str, neutral: str, target: str) -> dict[str, float]:
    rows = []
    for _, group in frame.groupby("datetime", sort=True):
        ok = (
            np.isfinite(group[raw]) & np.isfinite(group[neutral]) & np.isfinite(group[target])
        ).to_numpy()
        if ok.sum() < 2:
            continue
        g = group.loc[ok]
        rows.append(
            {
                "raw_ic": stats.pearsonr(g[raw], g[target])[0],
                "neutralized_ic": stats.pearsonr(g[neutral], g[target])[0],
                "raw_rankic": stats.spearmanr(g[raw], g[target])[0],
                "neutralized_rankic": stats.spearmanr(g[neutral], g[target])[0],
            }
        )
    daily = pd.DataFrame(rows)
    out = {column: float(daily[column].mean()) for column in daily.columns}
    out["dates"] = int(len(daily))
    out["ic_retention_ratio"] = out["neutralized_ic"] / out["raw_ic"]
    out["rankic_retention_ratio"] = out["neutralized_rankic"] / out["raw_rankic"]
    return out


def main() -> None:
    args = parse_args()
    signal = _read_signal(args.signal, args.signal_col)
    exposure = pd.read_parquet(
        args.exposure_panel, columns=[*KEYS, args.industry_col, args.market_cap_col]
    )
    exposure["datetime"] = pd.to_datetime(exposure["datetime"])
    exposure["instrument"] = exposure["instrument"].astype(str).str.strip()
    exposure = exposure[
        exposure["datetime"].between(signal["datetime"].min(), signal["datetime"].max())
    ]
    label_path = args.label_panel or args.signal
    labels = _read_labels(label_path, args.target_col, signal["datetime"])

    spec = NeutralizationSpec(
        exposures=(
            NeutralizationExposure("industry", args.industry_col, "categorical"),
            NeutralizationExposure("size", args.market_cap_col, "continuous", "log"),
        ),
        min_observations=args.min_observations,
        min_residual_dof=args.min_residual_dof,
        missing_exposure_policy="drop",
        insufficient_policy="nan",
    )

    t0 = time.perf_counter()
    panel_result = neutralize_factor_panel(signal, exposure, spec=spec)
    t_panel = time.perf_counter() - t0
    t0 = time.perf_counter()
    matrix_result = neutralize_factor_matrix(signal, exposure, spec=spec)
    t_matrix = time.perf_counter() - t0

    kernel = panel_result.panel[
        [*KEYS, "raw_factor_value", "factor_value", "neutralization_status"]
    ]
    merged = kernel.merge(exposure, on=KEYS, how="left", validate="one_to_one")
    merged = merged.rename(columns={"raw_factor_value": "factor_value_raw"})
    merged["factor_value"] = merged["factor_value_raw"]
    resid_a, resid_b, indep_meta = independent_residuals(
        merged,
        industry_col=args.industry_col,
        cap_col=args.market_cap_col,
        min_obs=args.min_observations,
        min_dof=args.min_residual_dof,
    )
    kernel_resid = kernel["factor_value"].to_numpy(dtype=float)
    matrix_resid = matrix_result.values.merge(kernel[KEYS], on=KEYS, how="right")[
        "factor_value"
    ].to_numpy(dtype=float)

    def _compare(lhs: np.ndarray, rhs: np.ndarray) -> dict[str, Any]:
        both = np.isfinite(lhs) & np.isfinite(rhs)
        nan_mismatch = int((np.isfinite(lhs) != np.isfinite(rhs)).sum())
        diff = np.abs(lhs[both] - rhs[both])
        return {
            "common_keys": int(both.sum()),
            "nan_mismatch": nan_mismatch,
            "max_abs_diff": float(diff.max()) if diff.size else 0.0,
            "value_diff_gt_1e-10": int((diff > 1e-10).sum()),
        }

    merged["neutralized_kernel"] = kernel_resid
    evaluation = evaluate_neutralization(
        panel_result, labels, target_col=args.target_col, min_observations=args.min_observations
    )
    ic_frame = merged.merge(labels, on=KEYS, how="left")
    ic_indep = independent_ic(ic_frame, "factor_value_raw", "neutralized_kernel", args.target_col)
    ic_kernel = {
        key: evaluation.summary.get(key)
        for key in (
            "dates",
            "raw_ic_mean",
            "neutralized_ic_mean",
            "ic_retention_ratio",
            "raw_rankic_mean",
            "neutralized_rankic_mean",
            "rankic_retention_ratio",
        )
    }
    ic_diff = {
        "raw_ic": abs(ic_kernel["raw_ic_mean"] - ic_indep["raw_ic"]),
        "neutralized_ic": abs(ic_kernel["neutralized_ic_mean"] - ic_indep["neutralized_ic"]),
        "raw_rankic": abs(ic_kernel["raw_rankic_mean"] - ic_indep["raw_rankic"]),
        "neutralized_rankic": abs(
            ic_kernel["neutralized_rankic_mean"] - ic_indep["neutralized_rankic"]
        ),
        "dates": ic_kernel["dates"] - ic_indep["dates"],
    }

    report = {
        "signal": str(args.signal),
        "signal_rows": int(len(signal)),
        "dates": int(signal["datetime"].nunique()),
        "instruments": int(signal["instrument"].nunique()),
        "date_range": [str(signal["datetime"].min().date()), str(signal["datetime"].max().date())],
        "exposure_panel": str(args.exposure_panel),
        "label_panel": str(label_path),
        "target_col": args.target_col,
        "spec": {
            "exposures": [item.__dict__ for item in spec.exposures],
            "min_observations": spec.min_observations,
            "min_residual_dof": spec.min_residual_dof,
        },
        "kernel_panel_summary": panel_result.summary,
        "kernel_matrix_summary": matrix_result.summary,
        "status_counts": kernel["neutralization_status"].value_counts().to_dict(),
        "independent_ols": indep_meta,
        "residual_comparison": {
            "kernel_panel_vs_independent_design_a": _compare(kernel_resid, resid_a),
            "kernel_panel_vs_independent_design_b": _compare(kernel_resid, resid_b),
            "kernel_panel_vs_kernel_matrix": _compare(kernel_resid, matrix_resid),
        },
        "ic_comparison": {"kernel": ic_kernel, "independent_scipy": ic_indep, "abs_diff": ic_diff},
        "timing_seconds": {"panel_api": t_panel, "matrix_api": t_matrix},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str, ensure_ascii=False))
    print(json.dumps(report, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
