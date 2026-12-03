"""Data pipeline orchestration for feature panel and window dataset."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Any

import pandas as pd

from model_bench.core.artifact_spec import (
    DATASET_NAN_POLICY_KEY,
    FEATURE_PANEL_SPEC,
    WINDOW_DATASET_SPEC,
    stamp_npz_payload,
    write_parquet_with_spec,
)
from model_bench.core.config_contract import LISTING_AGE_BASIS
from model_bench.core.config_spec import ConfigValidationError
from model_bench.core.project import default_config

from .config import load_config, validate_data_config
from .filters import apply_trading_filters
from .instrument_codes import collapse_panel_vendor_collisions
from .io import load_json, load_parquet, save_json, save_npz
from .labels import (
    add_alphaloop_return_label,
    add_future_return_labels,
    add_strict_future_return_labels,
)
from .preprocess import (
    infer_feature_cols,
    preprocess_features,
    preprocess_features_alphaloop,
)
from .qlib_alpha158 import load_alpha158_data, load_raw_kline_data
from .qlib_universe import inspect_qlib_instrument_coverage
from .reference import maybe_join_reference_data
from .schemas import validate_cross_section_dataset, validate_feature_panel, validate_window_dataset
from .split import assign_time_split, get_split_summary
from .window import (
    build_cross_section_windows,
    build_flat_panel_dataset,
    build_single_asset_windows,
)


def build_feature_panel(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """
    Load configured features, add labels, split, preprocess features, and save panel.

    Returns:
        feature_panel_df, feature_cols, pipeline_stats
    """
    data_cfg = config["data"]
    labels_cfg = config["labels"]
    split_cfg = config["split"]
    outputs_cfg = config["outputs"]
    split_col = "split"
    profile = _dataset_profile(config)
    filter_cfg = config.get("trading_filter", {})
    cache_rebuild = bool(data_cfg.get("rebuild_from_feature_panel_cache", False))
    apply_filters = not cache_rebuild and profile != "alphaloop_compatible"
    if (
        apply_filters
        and bool(filter_cfg.get("enabled", False))
        and bool(filter_cfg.get("drop_new_listing", True))
        and "listing_age_basis" not in filter_cfg
    ):
        raise ConfigValidationError(
            "Building a panel from source with new-listing filtering enabled requires "
            f"trading_filter.listing_age_basis. Set it to {LISTING_AGE_BASIS!r}."
        )

    feature_source = _resolve_feature_source(config)

    source_mode = f"qlib_{feature_source}"
    # Bound on every runtime path (cache_rebuild gates the two assignments
    # below complementarily); the default just makes that provable to linters.
    filter_stats: dict[str, Any] = {}
    source_artifacts: dict[str, Any] = {}
    instrument_coverage_stats: dict[str, Any] = {
        "status": "not_checked",
        "reason": "feature_panel_cache" if cache_rebuild else "pending_qlib_load",
    }
    vendor_collision_stats: dict[str, Any] = {
        "resolve_collisions": [],
        "rows_before": 0,
        "rows_after": 0,
    }
    if cache_rebuild:
        source_mode = "feature_panel_cache"
        source_feature_panel_path = str(
            data_cfg.get("source_feature_panel_path") or outputs_cfg["feature_panel_path"]
        )
        source_feature_mapping_path = str(
            data_cfg.get("source_feature_mapping_path") or outputs_cfg["feature_mapping_path"]
        )
        source_artifacts = {
            "feature_panel": _verify_cache_source(
                source_feature_panel_path,
                data_cfg.get("source_feature_panel_sha256"),
                key="data.source_feature_panel_sha256",
            ),
            "feature_mapping": _verify_cache_source(
                source_feature_mapping_path,
                data_cfg.get("source_feature_mapping_sha256"),
                key="data.source_feature_mapping_sha256",
            ),
        }
        base_df = _load_cached_feature_panel_source(
            feature_panel_path=source_feature_panel_path,
        )
        feature_cols = _infer_feature_cols_from_config(base_df, config)
        feature_mapping = _load_cached_feature_mapping(
            mapping_path=source_feature_mapping_path,
            feature_cols=feature_cols,
        )
        filter_stats = {
            "enabled": False,
            "source_mode": source_mode,
            "source_feature_panel_path": source_feature_panel_path,
            "rows_before": int(len(base_df)),
            "rows_after": int(len(base_df)),
            "rows_dropped": 0,
            "drop_ratio": 0.0,
            "reason_counts": {},
            "field_stats": {},
        }
    else:
        start_time, end_time = _resolve_data_time_range(data_cfg)
        instrument_coverage_stats = inspect_qlib_instrument_coverage(
            provider_uri=str(data_cfg["provider_uri"]),
            market=str(data_cfg["market"]),
            end_time=end_time,
        )
        if feature_source == "raw_kline":
            raw_df, feature_cols, feature_mapping = load_raw_kline_data(
                provider_uri=data_cfg["provider_uri"],
                market=data_cfg["market"],
                start_time=start_time,
                end_time=end_time,
                freq=data_cfg.get("freq", "day"),
                region=data_cfg.get("region", "cn"),
                raw_fields=config.get("features", {}).get("raw_kline_fields"),
                raw_cols=config.get("features", {}).get("raw_kline_cols"),
            )
        elif feature_source == "alpha158":
            raw_df, feature_cols, feature_mapping = load_alpha158_data(
                provider_uri=data_cfg["provider_uri"],
                market=data_cfg["market"],
                start_time=start_time,
                end_time=end_time,
                freq=data_cfg.get("freq", "day"),
                region=data_cfg.get("region", "cn"),
            )
        else:
            raise ValueError(
                "Unsupported features.input_type. Expected 'alpha158' or 'raw_kline', "
                f"got {feature_source!r}."
            )
        raw_df = _apply_debug_small_sample(raw_df, data_cfg)
        base_df, vendor_collision_stats = collapse_panel_vendor_collisions(raw_df, config)

    base_df, reference_stats = maybe_join_reference_data(
        base_df,
        config,
        date_col="datetime",
        instrument_col="instrument",
    )

    split_df = assign_time_split(base_df, split_config=split_cfg, date_col="datetime")

    strict_label_audit: dict[str, Any] = {}
    if profile == "alphaloop_compatible":
        labeled_df, label_cols = add_alphaloop_return_label(
            base_df,
            provider_uri=str(data_cfg["provider_uri"]),
            market=str(data_cfg["market"]),
            expression=str(
                labels_cfg.get(
                    "alphaloop_expression",
                    "Ref($close, -2) / Ref($close, -1) - 1",
                )
            ),
            start_time=str(data_cfg["start_time"]),
            end_time=str(data_cfg["end_time"]),
            region=str(data_cfg.get("region", "cn")),
            instrument_col="instrument",
            date_col="datetime",
            label_col="label_1d",
        )
        labeled_df = assign_time_split(
            labeled_df,
            split_config=split_cfg,
            date_col="datetime",
        )
    elif profile == "strict_oos":
        calendar_dates, calendar_audit = _resolve_strict_calendar(base_df, data_cfg)
        labeled_df, label_cols, strict_label_audit = add_strict_future_return_labels(
            split_df,
            close_col=labels_cfg.get("close_col", "close"),
            horizons=labels_cfg.get("horizons", [1, 5, 10]),
            trade_delay=int(labels_cfg.get("trade_delay", 1)),
            instrument_col="instrument",
            date_col="datetime",
            split_col=split_col,
            calendar_dates=calendar_dates,
        )
        strict_label_audit.update(calendar_audit)
    else:
        # Pass split_col explicitly so future-return labels are generated within
        # each train/valid/test segment and cannot peek across split boundaries.
        labeled_df, label_cols = add_future_return_labels(
            split_df,
            close_col=labels_cfg.get("close_col", "close"),
            horizons=labels_cfg.get("horizons", [1, 5, 10]),
            trade_delay=int(labels_cfg.get("trade_delay", 1)),
            instrument_col="instrument",
            date_col="datetime",
            split_col=split_col,
        )

    # Labels must be computed on the complete price sequence.  Filtering first
    # would make a one-day label jump over removed trading dates.
    if apply_filters:
        filtered_df, filter_stats = apply_trading_filters(
            labeled_df,
            data_config=data_cfg,
            filter_config=filter_cfg,
            pipeline_config=config,
        )
    else:
        filtered_df = labeled_df

    should_preprocess = _should_preprocess_features(config, feature_source)
    if profile == "alphaloop_compatible":
        processed_df, preprocess_stats = preprocess_features_alphaloop(
            filtered_df,
            feature_cols=feature_cols,
        )
    elif cache_rebuild:
        processed_df = filtered_df.sort_values(["datetime", "instrument"]).reset_index(drop=True)
        preprocess_stats = {
            "enabled": False,
            "source_mode": source_mode,
            "skipped_reason": "reuse_preprocessed_feature_panel_cache",
            "num_rows": int(len(processed_df)),
            "num_features": int(len(feature_cols)),
        }
    elif should_preprocess:
        processed_df, preprocess_stats = preprocess_features(
            filtered_df, feature_cols=feature_cols, config=config
        )
    else:
        processed_df = filtered_df.sort_values(["datetime", "instrument"]).reset_index(drop=True)
        preprocess_stats = {
            "enabled": False,
            "source_mode": source_mode,
            "skipped_reason": "raw_kline_preserve_original_values"
            if feature_source == "raw_kline"
            else "preprocess_disabled",
            "num_rows": int(len(processed_df)),
            "num_features": int(len(feature_cols)),
        }

    validate_feature_panel(processed_df, feature_cols=feature_cols, label_cols=label_cols)
    write_parquet_with_spec(processed_df, outputs_cfg["feature_panel_path"], FEATURE_PANEL_SPEC)
    save_json(feature_mapping, outputs_cfg["feature_mapping_path"])

    stats = {
        "market": str(data_cfg.get("market", "")),
        "dataset_profile": profile,
        "instrument_coverage": instrument_coverage_stats,
        "feature_mapping_size": len(feature_mapping),
        "trading_filter": filter_stats,
        "preprocess": preprocess_stats,
        "reference": reference_stats,
        "vendor_code_collisions": vendor_collision_stats,
        "split_summary": get_split_summary(processed_df, split_col=split_col),
        "feature_panel_shape": list(processed_df.shape),
        "source_mode": source_mode,
        "strict_label_audit": strict_label_audit,
    }
    if cache_rebuild:
        stats["source_artifacts"] = source_artifacts
    return processed_df, feature_cols, stats


def _resolve_strict_calendar(
    base_df: pd.DataFrame, data_cfg: dict[str, Any]
) -> tuple[pd.DatetimeIndex, dict[str, str | None]]:
    """Return the trading dates and the provenance of the selected calendar."""
    panel_dates = pd.DatetimeIndex(pd.to_datetime(base_df["datetime"]).unique()).sort_values()
    provider_uri = str(data_cfg.get("provider_uri") or "")
    if not provider_uri:
        return panel_dates, {
            "calendar_source": "panel",
            "calendar_fallback_reason": "provider_uri_not_configured",
        }
    if not Path(provider_uri).exists():
        raise ValueError(
            "strict_oos provider_uri is configured but the provider path does not exist: "
            f"{provider_uri}"
        )
    try:
        import qlib
        from qlib.data import D

        qlib.init(provider_uri=provider_uri, region=str(data_cfg.get("region", "cn")))
        calendar = D.calendar(
            start_time=str(panel_dates.min().date()),
            end_time=str(panel_dates.max().date()),
            freq=str(data_cfg.get("freq", "day")),
        )
    except Exception as exc:  # noqa: BLE001 - strict mode must expose calendar failures
        raise ValueError("strict_oos could not load the provider trading calendar.") from exc
    return pd.DatetimeIndex(pd.to_datetime(calendar)).sort_values().unique(), {
        "calendar_source": "provider",
        "calendar_fallback_reason": None,
    }


def _dataset_profile(config: dict[str, Any]) -> str:
    profile = str(config.get("dataset", {}).get("profile", "default")).strip().lower()
    if profile not in {"default", "alphaloop_compatible", "strict_oos"}:
        raise ValueError(
            "dataset.profile must be one of: default, alphaloop_compatible, strict_oos."
        )
    return profile


def _resolve_data_time_range(data_cfg: dict[str, Any]) -> tuple[str, str]:
    """Resolve data time range, supporting debug/small sample mode."""
    if bool(data_cfg.get("debug_small_sample", False)):
        debug_start = data_cfg.get("debug_start_time")
        debug_end = data_cfg.get("debug_end_time")
        if not debug_start or not debug_end:
            raise ValueError(
                "debug_small_sample is enabled, but debug_start_time/debug_end_time are missing."
            )
        return str(debug_start), str(debug_end)
    return str(data_cfg["start_time"]), str(data_cfg["end_time"])


def _apply_debug_small_sample(df: pd.DataFrame, data_cfg: dict[str, Any]) -> pd.DataFrame:
    """Optionally reduce instruments in debug mode for quick pipeline validation."""
    if not bool(data_cfg.get("debug_small_sample", False)):
        return df

    max_instruments = int(data_cfg.get("debug_max_instruments", 0))
    if max_instruments <= 0:
        return df

    selected = sorted(df["instrument"].astype(str).unique())[:max_instruments]
    sampled = df[df["instrument"].astype(str).isin(selected)].copy()
    return sampled.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _resolve_feature_source(config: dict[str, Any]) -> str:
    """Resolve the configured model input source."""
    features_cfg = config.get("features", {})
    input_type = features_cfg.get("input_type")
    if input_type is None:
        input_type = features_cfg.get("factor_set", "alpha158")
    key = str(input_type).strip().lower()
    aliases = {
        "factor": "alpha158",
        "factors": "alpha158",
        "alpha": "alpha158",
        "alpha158": "alpha158",
        "raw": "raw_kline",
        "raw_kline": "raw_kline",
        "ohlcv": "raw_kline",
        "ohlcva": "raw_kline",
        "olhcva": "raw_kline",
    }
    if key not in aliases:
        raise ValueError(
            "Unsupported features.input_type/factor_set. "
            f"Expected alpha158 or raw_kline, got {input_type!r}."
        )
    return aliases[key]


def _infer_feature_cols_from_config(df: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Infer feature columns according to the configured input source."""
    features_cfg = config.get("features", {})
    explicit_cols = features_cfg.get("feature_cols")
    if explicit_cols:
        feature_cols = [str(col).strip() for col in explicit_cols if str(col).strip()]
        if not feature_cols:
            raise ValueError("features.feature_cols is set but empty.")
        missing = [col for col in feature_cols if col not in df.columns]
        if missing:
            raise ValueError(
                "features.feature_cols contains columns missing from the feature panel: "
                + ", ".join(missing[:10])
            )
        return feature_cols

    feature_source = _resolve_feature_source(config)
    if feature_source == "raw_kline":
        raw_cols = features_cfg.get("raw_kline_cols") or [
            "open",
            "low",
            "high",
            "close",
            "volume",
            "amount",
        ]
        return [str(col).strip().lower() for col in raw_cols]
    return infer_feature_cols(
        df,
        feature_prefix=features_cfg.get("feature_prefix", "alpha_"),
    )


def _should_preprocess_features(config: dict[str, Any], feature_source: str) -> bool:
    """Preserve raw K-line values unless explicitly requested otherwise."""
    prep_cfg = config.get("preprocess", {})
    if not bool(prep_cfg.get("enabled", True)):
        return False
    if feature_source == "raw_kline":
        return bool(prep_cfg.get("raw_kline_enabled", False))
    return True


def build_window_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """
    Build window dataset from feature panel and save to npz.

    If feature panel does not exist yet, this function builds it first.
    """
    outputs_cfg = config["outputs"]
    feature_panel_path = outputs_cfg["feature_panel_path"]
    split_col = "split"
    profile = _dataset_profile(config)

    try:
        panel_df = load_parquet(feature_panel_path)
    except ValueError:
        panel_df, _, _ = build_feature_panel(config)

    feature_cols = _infer_feature_cols_from_config(panel_df, config)
    label_cols = (
        ["label_1d"]
        if profile == "alphaloop_compatible"
        else config["labels"].get("label_cols", ["label_1d", "label_5d", "label_10d"])
    )
    validate_feature_panel(panel_df, feature_cols=feature_cols, label_cols=label_cols)

    dataset_cfg = config["dataset"]
    drop_nan_window = bool(dataset_cfg.get("drop_nan_window", True))
    drop_nan_features = _optional_bool(dataset_cfg.get("drop_nan_features"))
    drop_nan_labels = _optional_bool(dataset_cfg.get("drop_nan_labels"))
    nan_policy = {
        "drop_nan_window": drop_nan_window,
        "drop_nan_features": drop_nan_window if drop_nan_features is None else drop_nan_features,
        "drop_nan_labels": drop_nan_window if drop_nan_labels is None else drop_nan_labels,
        "profile": profile,
    }
    layout = str(dataset_cfg.get("layout", "single_asset")).strip().lower()
    if profile == "alphaloop_compatible":
        dataset = build_flat_panel_dataset(
            panel_df,
            feature_cols=feature_cols,
            label_cols=label_cols,
            instrument_col="instrument",
            date_col="datetime",
            split_col=split_col,
            drop_nan_labels=True,
            dataset_profile=profile if profile != "default" else None,
        )
        validate_window_dataset(dataset)
    elif layout == "cross_section":
        cross_cfg = dataset_cfg.get("cross_section", {}) or {}
        dataset = build_cross_section_windows(
            panel_df,
            feature_cols=feature_cols,
            label_cols=label_cols,
            lookback=int(dataset_cfg["lookback"]),
            instrument_col="instrument",
            date_col="datetime",
            split_col=split_col,
            drop_nan_window=drop_nan_window,
            drop_nan_features=drop_nan_features,
            drop_nan_labels=drop_nan_labels,
            max_stocks=cross_cfg.get("max_stocks"),
            pad_value=float(cross_cfg.get("pad_value", 0.0)),
            dataset_profile=profile if profile != "default" else None,
        )
        validate_cross_section_dataset(dataset)
    elif layout == "single_asset":
        dataset = build_single_asset_windows(
            panel_df,
            feature_cols=feature_cols,
            label_cols=label_cols,
            lookback=int(dataset_cfg["lookback"]),
            instrument_col="instrument",
            date_col="datetime",
            split_col=split_col,
            drop_nan_window=drop_nan_window,
            drop_nan_features=drop_nan_features,
            drop_nan_labels=drop_nan_labels,
            dataset_profile=profile if profile != "default" else None,
        )
        validate_window_dataset(dataset)
    else:
        raise ValueError(f"Unsupported dataset.layout: {layout!r}")
    save_npz(
        stamp_npz_payload(
            dataset,
            WINDOW_DATASET_SPEC,
            metadata={DATASET_NAN_POLICY_KEY: nan_policy},
        ),
        outputs_cfg["dataset_path"],
    )
    return dataset


def _optional_bool(value: Any) -> bool | None:
    """Return an optional boolean without overriding legacy window semantics."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise ValueError(f"Dataset NaN policy must be boolean when configured, got {value!r}.")


_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_cache_source(path: str, pinned: Any, *, key: str) -> dict[str, Any]:
    """Hash a feature-panel cache source and check it against its pinned sha256 (internal #420).

    The observed hash is always recorded, so an unpinned run reports the value to pin. A pin
    makes the file's content the input identity: a missing file or different bytes fail the
    stage instead of rebuilding from whatever now sits at the path.
    """
    if pinned is not None and not (isinstance(pinned, str) and _SHA256_PATTERN.fullmatch(pinned)):
        raise ValueError(f"{key} must be 64 hex characters (sha256 of the file), got {pinned!r}.")
    file_path = Path(path)
    if not file_path.is_file():
        if pinned is not None:
            raise ValueError(f"{key} is pinned but the file it pins does not exist: {path}")
        return {"path": path, "sha256": None, "pinned": False}
    observed = _file_sha256(file_path)
    if pinned is not None and observed != pinned.lower():
        raise ValueError(
            f"Feature-panel cache source {path} does not match {key}: "
            f"expected {pinned.lower()}, found {observed}."
        )
    return {"path": path, "sha256": observed, "pinned": pinned is not None}


def _load_cached_feature_panel_source(feature_panel_path: str) -> pd.DataFrame:
    """Load an existing feature panel as the source for split-safe relabeling."""
    path = Path(feature_panel_path)
    if not path.exists():
        raise ValueError(
            "data.rebuild_from_feature_panel_cache=true requires an existing feature panel at "
            f"{feature_panel_path}"
        )
    cached = load_parquet(str(path))
    drop_cols = [col for col in cached.columns if col == "split" or str(col).startswith("label_")]
    base_df = cached.drop(columns=drop_cols, errors="ignore").copy()
    if "close" not in base_df.columns:
        raise ValueError(
            "Cached feature panel rebuild requires a 'close' column to regenerate labels."
        )
    return base_df.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _load_cached_feature_mapping(
    mapping_path: str,
    feature_cols: list[str],
) -> dict[str, Any]:
    """Reuse an existing feature mapping when rebuilding from cached feature panel."""
    path = Path(mapping_path)
    if path.exists():
        return load_json(str(path))
    return {str(col): str(col) for col in feature_cols}


def run_data_pipeline(config_path: str) -> None:
    """Run full data pipeline: load config, build feature panel, build window dataset."""
    config = load_config(config_path)
    validate_data_config(config)

    _, _, feature_stats = build_feature_panel(config)
    dataset = build_window_dataset(config)

    run_summary = {
        "config_path": config_path,
        "feature_stats": feature_stats,
        "dataset_shapes": {
            "X": list(dataset["X"].shape),
            "y": list(dataset["y"].shape),
        },
        "dataset_path": config["outputs"]["dataset_path"],
        "feature_panel_path": config["outputs"]["feature_panel_path"],
        "feature_mapping_path": config["outputs"]["feature_mapping_path"],
    }
    meta_path = f"{config['paths']['output_dir'].rstrip('/')}/data_pipeline_summary.json"
    save_json(run_summary, meta_path)
    print("Data pipeline completed.")
    print(f"Feature panel saved to: {config['outputs']['feature_panel_path']}")
    print(f"Feature mapping saved to: {config['outputs']['feature_mapping_path']}")
    print(f"Dataset npz saved to: {config['outputs']['dataset_path']}")
    print(f"Pipeline summary saved to: {meta_path}")


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for data pipeline entrypoint."""
    parser = argparse.ArgumentParser(description="Run model-bench data pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default=default_config("config.yaml"),
        help="Path to YAML config file.",
    )
    return parser


def main() -> None:
    """CLI entrypoint for `python -m model_bench.data.dataset`."""
    args = _build_arg_parser().parse_args()
    run_data_pipeline(args.config)


if __name__ == "__main__":
    main()
