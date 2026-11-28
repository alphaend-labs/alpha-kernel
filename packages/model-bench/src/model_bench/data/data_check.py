"""Data quality check script for feature panel and window dataset."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model_bench.core.project import default_config

from .config import load_config, validate_data_config
from .dataset import _resolve_strict_calendar
from .io import load_npz, load_parquet
from .labels import add_strict_future_return_labels
from .schemas import infer_dataset_layout


def run_data_check(config_path: str) -> tuple[str, str]:
    """Run data checks and return the report text and overall status."""
    config = load_config(config_path)
    validate_data_config(config)

    feature_panel_path = config["outputs"]["feature_panel_path"]
    dataset_path = config["outputs"]["dataset_path"]
    report_path = config["outputs"]["report_path"]

    lines: list[str] = []
    lines.append("=== model-bench Data Check Report ===")
    lines.append(f"config_path: {config_path}")
    lines.append(
        "dataset_profile: "
        + str(config.get("dataset", {}).get("profile", "default")).strip().lower()
    )

    if not Path(feature_panel_path).exists():
        raise ValueError(f"Feature panel does not exist: {feature_panel_path}")
    if not Path(dataset_path).exists():
        raise ValueError(f"Dataset npz does not exist: {dataset_path}")

    panel = load_parquet(feature_panel_path)
    dataset = load_npz(dataset_path)

    lines.extend(_check_feature_panel(panel, config))
    lines.extend(_check_window_dataset(dataset))
    lines.extend(_check_window_dataset_split_safe_labels(panel, dataset, config))

    status = _report_status(lines)
    lines.append(f"overall_status: {status}")
    report_text = "\n".join(lines)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"\nReport saved to: {report_path}")
    return report_text, status


def _report_status(lines: list[str]) -> str:
    """Return PASS, FAIL, or INCOMPLETE from explicit check statuses."""
    statuses = [
        match.group(1)
        for line in lines
        if (
            match := re.fullmatch(
                r"[^:]+_status: (PASS|FAIL|INCOMPLETE|NOT_APPLICABLE)(?: .*)?", line
            )
        )
    ]
    if "FAIL" in statuses:
        return "FAIL"
    if "INCOMPLETE" in statuses:
        return "INCOMPLETE"
    return "PASS" if statuses else "INCOMPLETE"


def _check_feature_panel(panel: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Create report lines for feature panel diagnostics."""
    lines: list[str] = []
    lines.append("\n--- Feature Panel ---")
    lines.append(f"shape: {panel.shape}")
    lines.append(f"date_range: {panel['datetime'].min()} -> {panel['datetime'].max()}")
    lines.append(f"num_instruments: {panel['instrument'].nunique()}")

    feature_cols = _infer_feature_cols(panel, config)
    lines.append(f"num_features: {len(feature_cols)}")
    lines.append(f"feature_cols: {feature_cols[:10]}")
    lines.append(f"close_exists: {'close' in panel.columns}")

    label_cols = [col for col in panel.columns if str(col).startswith("label_")]
    for col in label_cols:
        miss_rate = float(panel[col].isna().mean()) if len(panel) > 0 else math.nan
        lines.append(f"{col}_missing_ratio: {miss_rate:.6f}")

    if "split" in panel.columns:
        split_counts = panel["split"].value_counts(dropna=False).to_dict()
        lines.append(f"split_counts: {split_counts}")
        for split_name, group in panel.groupby("split"):
            lines.append(
                f"split_{split_name}_date_range: {group['datetime'].min()} -> {group['datetime'].max()}"
            )

    numeric = panel.select_dtypes(include=[np.number])
    has_nan = bool(numeric.isna().any().any())
    has_inf = bool(np.isinf(numeric.to_numpy()).any()) if not numeric.empty else False
    lines.append(f"numeric_has_nan: {has_nan}")
    lines.append(f"numeric_has_inf: {has_inf}")
    profile = str(config.get("dataset", {}).get("profile", "default")).strip().lower()
    if profile == "strict_oos":
        lines.extend(_check_strict_label_audit(panel, config))
    else:
        lines.extend(_check_split_safe_labels(panel, config))
    return lines


def _infer_feature_cols(panel: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Infer feature columns for diagnostics using the same source convention as data build."""
    features_cfg = config.get("features", {})
    input_type = str(features_cfg.get("input_type") or features_cfg.get("factor_set", "alpha158"))
    input_type = input_type.strip().lower()
    if input_type in {"raw", "raw_kline", "ohlcv", "ohlcva", "olhcva"}:
        raw_cols = features_cfg.get("raw_kline_cols") or [
            "open",
            "low",
            "high",
            "close",
            "volume",
            "amount",
        ]
        return [str(col).strip().lower() for col in raw_cols if col in panel.columns]
    prefix = str(features_cfg.get("feature_prefix", "alpha_"))
    return [col for col in panel.columns if str(col).startswith(prefix)]


def _check_split_safe_labels(panel: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Verify labels are generated within each split segment."""
    lines: list[str] = []
    label_cfg = config.get("labels", {})
    trade_delay = int(label_cfg.get("trade_delay", 1))
    horizons = [int(horizon) for horizon in label_cfg.get("horizons", [1, 5, 10])]

    if "split" not in panel.columns or "close" not in panel.columns:
        lines.append("split_safe_label_check: skipped (missing split or close column)")
        lines.append("split_safe_label_status: INCOMPLETE")
        return lines
    if (
        str(config.get("dataset", {}).get("profile", "default")).strip().lower()
        == "alphaloop_compatible"
    ):
        lines.append(
            "split_safe_label_check: not applicable "
            "(alphaloop_compatible labels are computed on the full series by contract)"
        )
        lines.append("split_safe_label_status: NOT_APPLICABLE")
        return lines
    if bool(config.get("trading_filter", {}).get("enabled", False)):
        lines.append(
            "split_safe_label_check: not applicable (labels precede row-level trading filters)"
        )
        lines.append("split_safe_label_status: NOT_APPLICABLE")
        return lines

    work = panel.sort_values(["instrument", "datetime"]).reset_index(drop=True).copy()
    grouped = work.groupby(["instrument", "split"], group_keys=False, sort=False)

    lines.append("split_safe_label_check: enabled")
    lines.append(f"split_safe_label_trade_delay: {trade_delay}")
    failed = False
    incomplete = False
    for horizon in horizons:
        label_col = f"label_{horizon}d"
        if label_col not in work.columns:
            lines.append(f"{label_col}_split_safe_check: skipped (label missing)")
            incomplete = True
            continue

        expected = (
            grouped["close"].shift(-(trade_delay + horizon)) / grouped["close"].shift(-trade_delay)
            - 1.0
        )
        actual = pd.to_numeric(work[label_col], errors="coerce")
        both_nan = expected.isna() & actual.isna()
        comparable = expected.notna() & actual.notna()
        mismatch = comparable & ((expected - actual).abs() > 1.0e-10)
        invalid_nan_pattern = ~(both_nan | comparable)

        lines.append(f"{label_col}_split_safe_mismatch_count: {int(mismatch.sum())}")
        lines.append(
            f"{label_col}_split_safe_nan_pattern_violations: {int(invalid_nan_pattern.sum())}"
        )
        lines.append(f"{label_col}_split_safe_comparable_count: {int(comparable.sum())}")
        failed |= bool(mismatch.any() or invalid_nan_pattern.any())
    status = "FAIL" if failed else "INCOMPLETE" if incomplete else "PASS"
    lines.append(f"split_safe_label_status: {status}")
    return lines


def _check_strict_label_audit(panel: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Recompute strict label audit diagnostics from the saved panel."""
    labels_cfg = config.get("labels", {})
    calendar_dates, calendar_audit = _resolve_strict_calendar(panel, config.get("data", {}))
    relabeled_panel, label_cols, audit = add_strict_future_return_labels(
        panel,
        close_col=str(labels_cfg.get("close_col", "close")),
        horizons=[int(value) for value in labels_cfg.get("horizons", [1, 5, 10])],
        trade_delay=int(labels_cfg.get("trade_delay", 1)),
        instrument_col="instrument",
        date_col="datetime",
        split_col="split",
        calendar_dates=calendar_dates,
    )
    label_mismatch_count = 0
    missing_label_columns: list[str] = []
    expected_index = relabeled_panel.set_index(["instrument", "datetime"]).sort_index().index
    actual_index = panel.set_index(["instrument", "datetime"]).sort_index().index
    if not expected_index.equals(actual_index):
        label_mismatch_count += max(len(expected_index), len(actual_index))
    for label_col in label_cols:
        if label_col not in panel.columns:
            missing_label_columns.append(label_col)
            continue
        expected = pd.to_numeric(
            relabeled_panel.set_index(["instrument", "datetime"]).sort_index()[label_col],
            errors="coerce",
        )
        actual_raw = panel.set_index(["instrument", "datetime"]).sort_index()[label_col]
        actual = pd.to_numeric(actual_raw, errors="coerce")
        if not expected.index.equals(actual.index):
            label_mismatch_count += max(len(expected), len(actual))
            continue
        mismatch = ~np.isclose(
            expected.to_numpy(dtype=float),
            actual.to_numpy(dtype=float),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        mismatch |= actual_raw.notna().to_numpy() & actual.isna().to_numpy()
        label_mismatch_count += int(mismatch.sum())
    label_status = "PASS" if not missing_label_columns and label_mismatch_count == 0 else "FAIL"
    lines = [
        f"strict_label_audit_status: {label_status}",
        "strict_label_audit_scope: recomputed_from_saved_panel_and_compared",
        f"strict_label_saved_label_mismatch_count: {label_mismatch_count}",
        "strict_label_saved_label_missing_columns: "
        + (", ".join(missing_label_columns) if missing_label_columns else "none"),
        f"strict_label_calendar_source: {calendar_audit['calendar_source']}",
        f"strict_label_calendar_fallback_reason: {calendar_audit['calendar_fallback_reason'] or 'none'}",
        f"strict_label_calendar: {audit['calendar_start']} -> {audit['calendar_end']}",
        f"strict_label_calendar_size: {audit['calendar_size']}",
        f"strict_label_trade_delay: {audit['trade_delay']}",
    ]
    for boundary_name, boundary in audit["boundaries"].items():
        for label_col, stats in boundary["horizons"].items():
            prefix = f"strict_label_{boundary_name}_{label_col}"
            lines.extend(
                [
                    f"{prefix}_crossing_sample_count: {stats['crossing_sample_count']}",
                    f"{prefix}_cleared_count: {stats['cleared_count']}",
                    f"{prefix}_retained_count: {stats['retained_count']}",
                    f"{prefix}_cleared_label_dates: {stats['cleared_label_start_date']} -> {stats['cleared_label_end_date']}",
                    f"{prefix}_retained_label_dates: {stats['retained_label_start_date']} -> {stats['retained_label_end_date']}",
                ]
            )
    for label_col, stats in audit["horizons"].items():
        prefix = f"strict_label_horizon_{label_col}"
        lines.extend(
            [
                f"{prefix}_candidate_count: {stats['candidate_count']}",
                f"{prefix}_retained_count: {stats['retained_count']}",
                f"{prefix}_calendar_unavailable_count: {stats.get('calendar_unavailable_count', 0)}",
                f"{prefix}_panel_row_missing_count: {stats.get('panel_row_missing_count', 0)}",
                f"{prefix}_panel_row_missing_after_last_observation_count: {stats.get('panel_row_missing_after_last_observation_count', 0)}",
                f"{prefix}_panel_row_missing_with_later_observation_count: {stats.get('panel_row_missing_with_later_observation_count', 0)}",
                f"{prefix}_close_value_missing_count: {stats.get('close_value_missing_count', 0)}",
                f"{prefix}_zero_base_price_count: {stats.get('zero_base_price_count', 0)}",
                f"{prefix}_label_dates: {stats['label_start_date']} -> {stats['label_end_date']}",
            ]
        )
    for split_name, stats in audit["splits"].items():
        prefix = f"strict_label_split_{split_name}"
        lines.extend(
            [
                f"{prefix}_sample_count: {stats['sample_count']}",
                f"{prefix}_candidate_count: {stats['candidate_count']}",
                f"{prefix}_retained_count: {stats['retained_count']}",
                f"{prefix}_cleared_count: {stats['cleared_count']}",
                f"{prefix}_calendar_unavailable_count: {stats.get('calendar_unavailable_count', 0)}",
            ]
        )
        for label_col, label_stats in stats.items():
            if not str(label_col).startswith("label_"):
                continue
            label_prefix = f"{prefix}_{label_col}"
            lines.extend(
                [
                    f"{label_prefix}_candidate_count: {label_stats['candidate_count']}",
                    f"{label_prefix}_retained_count: {label_stats['retained_count']}",
                    f"{label_prefix}_cleared_count: {label_stats['cleared_count']}",
                    f"{label_prefix}_calendar_unavailable_count: {label_stats.get('calendar_unavailable_count', 0)}",
                    f"{label_prefix}_panel_row_missing_count: {label_stats.get('panel_row_missing_count', 0)}",
                    f"{label_prefix}_panel_row_missing_after_last_observation_count: {label_stats.get('panel_row_missing_after_last_observation_count', 0)}",
                    f"{label_prefix}_panel_row_missing_with_later_observation_count: {label_stats.get('panel_row_missing_with_later_observation_count', 0)}",
                    f"{label_prefix}_close_value_missing_count: {label_stats.get('close_value_missing_count', 0)}",
                    f"{label_prefix}_zero_base_price_count: {label_stats.get('zero_base_price_count', 0)}",
                ]
            )
    return lines


def _check_window_dataset_split_safe_labels(
    panel: pd.DataFrame,
    dataset: dict[str, Any],
    config: dict[str, Any],
) -> list[str]:
    """Detect finite dataset targets whose horizon crosses a split boundary.

    The calendar is built from the filtered panel, so an individual instrument
    that disappears near a split boundary can still hide a crossing label. The
    data stage must retain pre-filter per-instrument row counts to eliminate
    this limitation; until then, this check prioritizes avoiding false failures.
    """
    lines: list[str] = []
    if infer_dataset_layout(dataset) != "single_asset":
        lines.append("dataset_split_safe_label_check: skipped (single_asset only)")
        lines.append("dataset_split_safe_status: INCOMPLETE")
        return lines

    required_panel = {"datetime", "instrument", "split", "close"}
    if not required_panel.issubset(panel.columns):
        missing = sorted(required_panel.difference(panel.columns))
        lines.append(
            f"dataset_split_safe_label_check: skipped (panel missing {', '.join(missing)})"
        )
        lines.append("dataset_split_safe_status: INCOMPLETE")
        return lines

    y = np.asarray(dataset["y"])
    if y.ndim != 2:
        lines.append("dataset_split_safe_label_check: skipped (expected y with shape [N, K])")
        lines.append("dataset_split_safe_status: INCOMPLETE")
        return lines
    if not all(
        len(np.asarray(dataset[key])) == y.shape[0] for key in ("datetime", "instrument", "split")
    ):
        lines.append("dataset_split_safe_label_check: skipped (dataset arrays are misaligned)")
        lines.append("dataset_split_safe_status: INCOMPLETE")
        return lines

    raw_label_cols = dataset.get("label_cols")
    if raw_label_cols is None:
        raw_label_cols = config.get("labels", {}).get("label_cols", [])
    label_cols = [str(value) for value in np.asarray(raw_label_cols).reshape(-1).tolist()]
    if len(label_cols) != y.shape[1]:
        lines.append(
            "dataset_split_safe_label_check: skipped "
            f"(label_cols={len(label_cols)} does not match y columns={y.shape[1]})"
        )
        lines.append("dataset_split_safe_status: INCOMPLETE")
        return lines

    horizons: list[int] = []
    for label_col in label_cols:
        match = re.fullmatch(r"label_(\d+)d", label_col)
        if match is None:
            lines.append(
                f"dataset_split_safe_label_check: skipped (cannot infer horizon from {label_col!r})"
            )
            lines.append("dataset_split_safe_status: INCOMPLETE")
            return lines
        horizons.append(int(match.group(1)))

    work = panel[["datetime", "instrument", "split", "close"]].copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["instrument"] = work["instrument"].astype(str)
    work["split"] = work["split"].astype(str)
    if work.duplicated(["datetime", "instrument"]).any():
        lines.append("dataset_split_safe_label_check: skipped (panel has duplicate keys)")
        lines.append("dataset_split_safe_status: INCOMPLETE")
        return lines
    work = work.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    calendar = work[["datetime", "split"]].drop_duplicates()
    if calendar.duplicated("datetime").any():
        lines.append(
            "dataset_split_safe_label_check: skipped (one calendar date belongs to multiple splits)"
        )
        lines.append("dataset_split_safe_status: INCOMPLETE")
        return lines
    calendar = calendar.sort_values(["split", "datetime"]).reset_index(drop=True)
    calendar["position"] = calendar.groupby("split", sort=False).cumcount()
    calendar["split_size"] = calendar.groupby("split", sort=False)["datetime"].transform("size")
    trade_delay = int(config.get("labels", {}).get("trade_delay", 1))

    panel_keys = pd.MultiIndex.from_frame(work[["datetime", "instrument", "split"]])
    dataset_keys = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(dataset["datetime"]),
            np.asarray(dataset["instrument"]).astype(str),
            np.asarray(dataset["split"]).astype(str),
        ],
        names=["datetime", "instrument", "split"],
    )
    positions = panel_keys.get_indexer(dataset_keys)
    unknown = positions < 0
    known = ~unknown

    calendar_keys = pd.MultiIndex.from_frame(calendar[["datetime", "split"]])
    dataset_calendar_keys = pd.MultiIndex.from_arrays(
        [pd.to_datetime(dataset["datetime"]), np.asarray(dataset["split"]).astype(str)],
        names=["datetime", "split"],
    )
    calendar_positions = calendar_keys.get_indexer(dataset_calendar_keys)
    expected_valid = np.ones(y.shape, dtype=bool)
    calendar_known = calendar_positions >= 0
    calendar_rows = calendar.iloc[calendar_positions[calendar_known]]
    for column, horizon in enumerate(horizons):
        required_offset = trade_delay + horizon
        expected_valid[calendar_known, column] = (
            calendar_rows["position"].to_numpy() + required_offset
            < calendar_rows["split_size"].to_numpy()
        )
    crossing_by_horizon = known[:, None] & ~expected_valid & np.isfinite(y)
    crossing = crossing_by_horizon.any(axis=1)

    lines.append("dataset_split_safe_label_check: enabled")
    lines.append(f"dataset_split_safe_label_trade_delay: {trade_delay}")
    lines.append(f"dataset_split_safe_label_horizons: {horizons}")
    lines.append(f"dataset_split_safe_unknown_key_count: {int(unknown.sum())}")
    for column, label_col in enumerate(label_cols):
        lines.append(
            f"dataset_split_safe_{label_col}_crossing_count: "
            f"{int(crossing_by_horizon[:, column].sum())}"
        )
    lines.append(f"dataset_split_safe_crossing_row_count: {int(crossing.sum())}")
    if unknown.any():
        lines.append(
            "dataset_split_safe_unknown_samples: "
            f"{pd.DataFrame({'datetime': pd.to_datetime(dataset['datetime'])[unknown], 'instrument': np.asarray(dataset['instrument']).astype(str)[unknown], 'split': np.asarray(dataset['split']).astype(str)[unknown]}).head(5).to_dict('records')}"
        )
    profile = str(config.get("dataset", {}).get("profile", "default")).strip().lower()
    if crossing.any():
        crossing_indexes = np.flatnonzero(crossing)[:5]
        sample = pd.DataFrame(
            {
                "datetime": pd.to_datetime(dataset["datetime"])[crossing_indexes],
                "instrument": np.asarray(dataset["instrument"]).astype(str)[crossing_indexes],
                "split": np.asarray(dataset["split"]).astype(str)[crossing_indexes],
                "crossing_labels": [
                    [label_cols[column] for column in np.flatnonzero(crossing_by_horizon[index])]
                    for index in crossing_indexes
                ],
            }
        )
        lines.append(f"dataset_split_safe_crossing_samples: {sample.to_dict('records')}")
    if unknown.any():
        lines.append("dataset_split_safe_status: FAIL (unknown dataset/panel keys)")
    elif profile == "alphaloop_compatible":
        lines.append(
            "dataset_split_safe_status: NOT_APPLICABLE "
            "(alphaloop_compatible labels are computed on the full series by contract)"
        )
    elif crossing.any():
        lines.append("dataset_split_safe_status: FAIL")
    else:
        lines.append("dataset_split_safe_status: PASS")
    return lines


def _check_window_dataset(dataset: dict[str, Any]) -> list[str]:
    """Create report lines for window dataset diagnostics."""
    lines: list[str] = []
    lines.append("\n--- Window Dataset ---")

    required = ["X", "y", "instrument", "datetime", "split"]
    for key in required:
        if key not in dataset:
            raise ValueError(f"Dataset npz missing key: {key}")

    x = dataset["X"]
    y = dataset["y"]
    split = dataset["split"]
    layout = infer_dataset_layout(dataset)

    lines.append(f"dataset_layout: {layout}")
    lines.append(f"X_shape: {x.shape}")
    lines.append(f"y_shape: {y.shape}")
    if layout == "cross_section":
        valid_mask = dataset.get("valid_mask")
        if valid_mask is None:
            raise ValueError("Cross-section dataset npz missing key: valid_mask")
        valid_count = int(np.asarray(valid_mask).sum())
        total_slots = int(np.asarray(valid_mask).size)
        coverage = valid_count / total_slots if total_slots else math.nan
        lines.append(f"num_dates: {x.shape[0]}")
        lines.append(f"num_stocks: {x.shape[1] if x.ndim >= 2 else 0}")
        lines.append(f"valid_stock_slots: {valid_count}")
        lines.append(f"total_stock_slots: {total_slots}")
        lines.append(f"valid_mask_coverage: {coverage:.6f}")
    else:
        lines.append(f"num_samples: {x.shape[0]}")
    lines.append(f"split_counts: {pd.Series(split).value_counts(dropna=False).to_dict()}")

    x_has_nan = bool(np.isnan(x).any()) if np.issubdtype(x.dtype, np.number) else False
    y_has_nan = bool(np.isnan(y).any()) if np.issubdtype(y.dtype, np.number) else False
    x_has_inf = bool(np.isinf(x).any()) if np.issubdtype(x.dtype, np.number) else False
    y_has_inf = bool(np.isinf(y).any()) if np.issubdtype(y.dtype, np.number) else False

    lines.append(f"X_has_nan: {x_has_nan}")
    lines.append(f"y_has_nan: {y_has_nan}")
    lines.append(f"X_has_inf: {x_has_inf}")
    lines.append(f"y_has_inf: {y_has_inf}")
    return lines


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for data check entrypoint."""
    parser = argparse.ArgumentParser(description="Run model-bench data checks.")
    parser.add_argument(
        "--config",
        type=str,
        default=default_config("config.yaml"),
        help="Path to YAML config file.",
    )
    return parser


def main() -> int:
    """CLI entrypoint for `python -m model_bench.data.data_check`."""
    args = _build_arg_parser().parse_args()
    _, status = run_data_check(args.config)
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
