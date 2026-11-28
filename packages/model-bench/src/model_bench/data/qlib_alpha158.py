"""Qlib data adapters for Alpha158 factors and market fields."""

from __future__ import annotations

import pandas as pd

from factor_kernel.data.qlib import _flatten_columns, _normalize_index, init_qlib

__all__ = ["init_qlib", "_flatten_columns", "_normalize_index", "load_alpha158_data"]

DEFAULT_RAW_KLINE_FIELDS: dict[str, str] = {
    "open": "$open",
    "low": "$low",
    "high": "$high",
    "close": "$close",
    "volume": "$volume",
    "amount": "$amount",
}


def load_alpha158_data(
    provider_uri: str,
    market: str,
    start_time: str,
    end_time: str,
    freq: str = "day",
    region: str = "cn",
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """
    Load Alpha158 feature data and basic market fields from qlib.

    Returns:
        df: DataFrame with columns [datetime, instrument, alpha_*, open, close, volume, amount]
        feature_cols: list of renamed alpha feature columns
        feature_mapping: mapping from original alpha col name to renamed alpha_###
    """
    init_qlib(provider_uri=provider_uri, region=region)

    try:
        from qlib.contrib.data.handler import Alpha158
    except ImportError as exc:
        raise ImportError(
            "Failed to import qlib Alpha158. Please ensure qlib[full] dependencies are installed."
        ) from exc

    try:
        handler = Alpha158(
            instruments=market,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
            infer_processors=[],
            learn_processors=[],
        )
        alpha_df = handler.fetch(col_set="feature")
    except Exception as exc:
        raise RuntimeError(
            "Failed to load Alpha158 features from qlib. "
            "Please verify provider_uri, market, and date range."
        ) from exc

    if alpha_df is None or alpha_df.empty:
        raise ValueError("Alpha158 feature dataframe is empty.")

    alpha_df = _normalize_index(alpha_df)
    alpha_df = _flatten_columns(alpha_df)

    original_feature_cols = [
        col for col in alpha_df.columns if col not in ["datetime", "instrument"]
    ]
    if len(original_feature_cols) == 0:
        raise ValueError("No feature columns found in Alpha158 output.")

    feature_mapping = {
        old_col: f"alpha_{idx:03d}" for idx, old_col in enumerate(original_feature_cols, start=1)
    }
    alpha_df = alpha_df.rename(columns=feature_mapping)
    feature_cols = list(feature_mapping.values())

    market_df = _load_market_data(
        market=market,
        start_time=start_time,
        end_time=end_time,
        freq=freq,
    )

    merged = pd.merge(
        alpha_df,
        market_df,
        on=["datetime", "instrument"],
        how="inner",
        validate="one_to_one",
    )
    merged = merged.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    market_cols = [col for col in ["open", "close", "volume", "amount"] if col in merged.columns]
    output_cols = ["datetime", "instrument"] + feature_cols + market_cols
    merged = merged[output_cols]
    return merged, feature_cols, feature_mapping


def load_raw_kline_data(
    provider_uri: str,
    market: str,
    start_time: str,
    end_time: str,
    freq: str = "day",
    region: str = "cn",
    raw_fields: dict[str, str] | list[str] | None = None,
    raw_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """
    Load raw OHLCVA K-line fields from qlib.

    Returns:
        df: DataFrame with columns [datetime, instrument, open, low, high, close, volume, amount]
        feature_cols: ordered raw K-line channel names
        feature_mapping: mapping from qlib field expression to canonical channel name
    """
    init_qlib(provider_uri=provider_uri, region=region)

    from qlib.data import D

    try:
        instruments = D.instruments(market=market)
    except TypeError:
        instruments = D.instruments(market)

    field_map = _resolve_raw_kline_fields(raw_fields=raw_fields, raw_cols=raw_cols)
    raw_df = D.features(
        instruments=instruments,
        fields=list(field_map.values()),
        start_time=start_time,
        end_time=end_time,
        freq=freq,
    )
    if raw_df is None or raw_df.empty:
        raise ValueError("Raw K-line dataframe is empty from qlib D.features.")

    raw_df = _normalize_index(raw_df)
    raw_df = _flatten_columns(raw_df)

    rename_map: dict[str, str] = {}
    for target_col, qlib_field in field_map.items():
        source_col = _find_field_column(raw_df, qlib_field)
        rename_map[source_col] = target_col

    out = raw_df.rename(columns=rename_map)
    feature_cols = list(field_map.keys())
    output_cols = ["datetime", "instrument"] + feature_cols
    missing = [col for col in output_cols if col not in out.columns]
    if missing:
        raise ValueError("Raw K-line dataframe missing columns after rename: " + ", ".join(missing))

    feature_mapping = {qlib_field: target_col for target_col, qlib_field in field_map.items()}
    return (
        out[output_cols].sort_values(["datetime", "instrument"]).reset_index(drop=True),
        feature_cols,
        feature_mapping,
    )


def _load_market_data(
    market: str,
    start_time: str,
    end_time: str,
    freq: str,
) -> pd.DataFrame:
    """Load basic market fields from qlib D.features and normalize column names."""
    from qlib.data import D

    try:
        instruments = D.instruments(market=market)
    except TypeError:
        instruments = D.instruments(market)

    merged: pd.DataFrame | None = None
    field_map = {
        "open": "$open",
        "close": "$close",
        "volume": "$volume",
        "amount": "$amount",
    }
    for target_col, field_expr in field_map.items():
        field_df = _load_single_market_field(
            instruments=instruments,
            field_expr=field_expr,
            target_col=target_col,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
            required=(target_col == "close"),
        )
        if field_df is None:
            continue
        if merged is None:
            merged = field_df
        else:
            merged = merged.merge(
                field_df,
                on=["datetime", "instrument"],
                how="outer",
                validate="one_to_one",
            )

    if merged is None or merged.empty:
        raise ValueError("Market dataframe is empty from qlib D.features.")

    merged = merged.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    assert merged is not None  # sort_values/reset_index are non-inplace; narrows type only
    if "close" not in merged.columns:
        raise ValueError("Market dataframe must contain 'close'.")
    return merged


def _load_single_market_field(
    instruments,
    field_expr: str,
    target_col: str,
    start_time: str,
    end_time: str,
    freq: str,
    required: bool,
) -> pd.DataFrame | None:
    """Load one qlib market field; optional fields may fall back to missing."""
    from qlib.data import D

    try:
        field_df = D.features(
            instruments=instruments,
            fields=[field_expr],
            start_time=start_time,
            end_time=end_time,
            freq=freq,
        )
    except Exception:
        if required:
            raise
        return None

    if field_df is None or field_df.empty:
        if required:
            raise ValueError(f"Required market field {field_expr!r} is empty from qlib D.features.")
        return None

    field_df = _normalize_index(field_df)
    field_df = _flatten_columns(field_df)
    source_col = _find_field_column(field_df, field_expr)
    field_df = field_df.rename(columns={source_col: target_col})
    return field_df[["datetime", "instrument", target_col]]


def _resolve_raw_kline_fields(
    raw_fields: dict[str, str] | list[str] | None,
    raw_cols: list[str] | None,
) -> dict[str, str]:
    """Resolve canonical output columns to qlib field expressions."""
    if raw_fields is None:
        default_cols = list(DEFAULT_RAW_KLINE_FIELDS)
        selected_cols = [str(col).strip().lower() for col in (raw_cols or default_cols)]
        missing = [col for col in selected_cols if col not in DEFAULT_RAW_KLINE_FIELDS]
        if missing:
            raise ValueError(
                "features.raw_kline_cols contains unsupported default columns: "
                + ", ".join(missing)
            )
        return {col: DEFAULT_RAW_KLINE_FIELDS[col] for col in selected_cols}

    if isinstance(raw_fields, dict):
        return {str(col).strip().lower(): str(field) for col, field in raw_fields.items()}

    selected_cols = [str(col).strip().lower() for col in (raw_cols or DEFAULT_RAW_KLINE_FIELDS)]
    fields = [str(field) for field in raw_fields]
    if len(fields) != len(selected_cols):
        raise ValueError(
            "features.raw_kline_fields list length must match features.raw_kline_cols length."
        )
    return dict(zip(selected_cols, fields, strict=True))


def _find_field_column(df: pd.DataFrame, qlib_field: str) -> str:
    """Find a flattened qlib column for a field expression like '$close'."""
    normalized = qlib_field.lstrip("$").lower()
    candidates = [
        col for col in df.columns if str(col).split("__")[-1].lstrip("$").lower() == normalized
    ]
    if not candidates:
        candidates = [col for col in df.columns if normalized in str(col).lower()]
    if not candidates:
        raise ValueError(f"Cannot find raw K-line field {qlib_field!r} in qlib dataframe.")
    return str(candidates[0])
