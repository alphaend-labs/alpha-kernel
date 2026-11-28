"""Public Qlib factor sets (Alpha158, Alpha360): definitions and panel computation."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from .qlib import _flatten_columns, _normalize_index, init_qlib

PUBLIC_FACTOR_SETS = frozenset({"alpha158", "alpha360"})

_HANDLER_IMPORTS: dict[str, str] = {
    "alpha158": "Alpha158",
    "alpha360": "Alpha360",
}

_EXPECTED_FACTOR_COUNTS: dict[str, int] = {
    "alpha158": 158,
    "alpha360": 360,
}

_ALPHA158_HANDLER_CONFIG: dict[str, Any] = {
    "kbar": {},
    "price": {
        "windows": [0],
        "feature": ["OPEN", "HIGH", "LOW", "VWAP"],
    },
    "rolling": {},
}


def extract_public_factor_definitions(
    factor_set: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract formula definitions for a public Qlib factor set (no market/date computation)."""
    key = _normalize_factor_set(factor_set)
    fields, qlib_names = _load_qlib_feature_config(key)
    prefix = key
    factors: list[dict[str, Any]] = []
    for idx, (qlib_name, expression) in enumerate(zip(qlib_names, fields, strict=True), start=1):
        factor_id = f"{prefix}_{idx:03d}"
        factors.append(
            {
                "factor_id": factor_id,
                "qlib_name": str(qlib_name),
                "expression": str(expression),
                "index": idx,
            }
        )

    expected = _EXPECTED_FACTOR_COUNTS.get(key)
    if expected is not None and len(factors) != expected:
        raise ValueError(f"{key} expected {expected} factors, got {len(factors)}.")

    meta = {
        "source": "qlib",
        "factor_set": key,
        "num_factors": len(factors),
        "handler_class": _HANDLER_IMPORTS[key],
        "handler_config": _ALPHA158_HANDLER_CONFIG if key == "alpha158" else None,
    }
    return factors, meta


def compute_public_factor_panel(
    factors: list[dict[str, Any]],
    *,
    provider_uri: str,
    market: str,
    start_time: str,
    end_time: str,
    freq: str = "day",
    region: str = "cn",
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """Evaluate public factor formulas on a given market universe and date range."""
    if not factors:
        raise ValueError("Factor definition list is empty.")

    init_qlib(provider_uri=provider_uri, region=region)
    from qlib.data import D

    try:
        instruments = D.instruments(market=market)
    except TypeError:
        instruments = D.instruments(market)

    expressions = [str(item["expression"]) for item in factors]
    factor_ids = [str(item["factor_id"]) for item in factors]
    qlib_names = [str(item["qlib_name"]) for item in factors]

    try:
        raw_df = D.features(
            instruments=instruments,
            fields=expressions,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to compute factor panel for market={market!r}, range={start_time}..{end_time}."
        ) from exc

    if raw_df is None or raw_df.empty:
        raise ValueError("Computed factor panel is empty.")

    work = _flatten_columns(_normalize_index(raw_df))
    rename_map = _build_expression_rename_map(work.columns, expressions, factor_ids)
    work = work.rename(columns=rename_map)
    missing = [factor_id for factor_id in factor_ids if factor_id not in work.columns]
    if missing:
        raise ValueError(f"Computed panel missing expected factor columns: {missing[:5]}")

    panel = (
        work[["datetime", "instrument", *factor_ids]]
        .sort_values(["datetime", "instrument"])
        .reset_index(drop=True)
    )
    feature_mapping = {
        qlib_name: factor_id for qlib_name, factor_id in zip(qlib_names, factor_ids, strict=True)
    }
    return panel, factor_ids, feature_mapping


def _normalize_factor_set(factor_set: str) -> str:
    key = str(factor_set).strip().lower()
    if key not in PUBLIC_FACTOR_SETS:
        raise ValueError(
            f"Unsupported public factor_set={factor_set!r}. Supported: {sorted(PUBLIC_FACTOR_SETS)}"
        )
    return key


def _load_qlib_feature_config(factor_set: str) -> tuple[list[str], list[str]]:
    try:
        from qlib.contrib.data.loader import Alpha158DL, Alpha360DL
    except ImportError as exc:
        raise ImportError(
            "Failed to import qlib.contrib.data.loader. Please ensure qlib is installed."
        ) from exc

    if factor_set == "alpha158":
        return Alpha158DL.get_feature_config(_ALPHA158_HANDLER_CONFIG)
    if factor_set == "alpha360":
        return Alpha360DL.get_feature_config()
    raise ValueError(f"Unsupported factor_set={factor_set!r}")


def _build_expression_rename_map(
    columns: pd.Index,
    expressions: list[str],
    factor_ids: list[str],
) -> dict[str, str]:
    rename_map: dict[str, str] = {}
    column_list = [str(col) for col in columns if str(col) not in {"datetime", "instrument"}]
    normalized_expressions = [_normalize_qlib_expression(expr) for expr in expressions]
    duplicate_expressions = sorted(
        expr for expr, count in Counter(normalized_expressions).items() if count > 1
    )
    if duplicate_expressions:
        raise ValueError(
            f"Duplicate qlib expressions cannot be renamed safely: {duplicate_expressions[:5]}."
        )
    if len(column_list) != len(expressions):
        raise ValueError(
            f"Column count mismatch: got {len(column_list)} feature columns, "
            f"expected {len(expressions)} expressions."
        )
    for col, expression, factor_id in zip(column_list, expressions, factor_ids, strict=True):
        if _normalize_qlib_expression(col) != _normalize_qlib_expression(expression):
            raise ValueError(
                f"Unexpected qlib feature column {col!r} at expected expression "
                f"position {expression!r}."
            )
        rename_map[col] = factor_id
    return rename_map


def _normalize_qlib_expression(expression: str) -> str:
    return "".join(str(expression).split())
