"""Join warehouse daily reference tables (tradability status, raw close, adjustment factor) into panels.

Semantics that consumers must respect (from the warehouse's table documentation):

- tradable ``= has_bar AND NOT paused``: ``paused`` alone under-reports long suspensions
  because Tushare ``suspend_d`` is not one row per day; ``has_bar`` is NULL where daily
  bars are not covered (2007) and then counts as unknown.
- ``high_limit / low_limit / pre_close / open_raw / close_raw`` are **raw exchange prices**. Never
  compare them with an adjusted panel price.
- ``limit_exempt = true`` marks days without price limits (STAR / registration-era ChiNext
  first 5 days, BSE first day, resumption and delisting-period first days); ``high_limit``
  and ``low_limit`` are NULL there and must not be read as 0 or as a limit hit.
- ``adj_factor`` is the backward factor only; a forward-adjusted series as of T is
  ``raw × adj_factor(t) / adj_factor(T)``.

The join is fail-closed. Reference columns feed the tradability filter, and a row
with no reference data silently becomes "tradable", so:

- a table that returns no rows for the requested window raises
  (``reference.allow_empty_tables: true`` degrades it to a warning);
- a panel row counts as *matched* only when its ``daily_status`` row exists — anchored
  on the columns the data-connector catalog declares non-null (``paused / is_st /
  limit_exempt``), not on "any reference column": a key that has ``close_raw`` or
  ``adj_factor`` but no status row would otherwise look covered while every
  tradability flag stays NULL;
- a matched share below ``reference.min_match_ratio`` (default 1.0: the upstream warehouse keeps a
  full listed-instrument × trading-day grid) raises with the unmatched instruments
  and dates named;
- a requested column the source does not provide is filled with NULL only if the
  catalog declares it nullable; a missing non-null column raises instead of being
  silently padded.
"""

from __future__ import annotations

import warnings
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd

from data_connector.catalog import get_dataset_spec
from data_connector.frame import PROVENANCE_ATTR
from model_bench.core.symbols import SymbolFormat, convert_symbol_series
from model_bench.core.vendor_codes import describe_vendor_join_collisions
from model_bench.data.connector import (
    DATASET_STORE_KEY,
    resolve_clickhouse_config,
    resolve_dataset_store,
    resolve_relative_path,
)
from model_bench.data.instrument_codes import (
    require_legacy_bse_resolved,
    resolve_vendor_code_resolver,
)
from model_bench.data.reference_tables import (
    fetch_adj_factor,
    fetch_daily_bar_close,
    fetch_daily_bar_open_close,
    fetch_daily_status,
)

JOIN_KEYS = ["trade_date", "wind_code"]

DAILY_STATUS_COLUMNS = [
    "paused",
    "has_bar",
    "high_limit",
    "low_limit",
    "pre_close",
    "limit_exempt",
]
ST_COLUMNS = ["is_st"]
DAILY_BAR_COLUMNS = ["close_raw"]
ADJ_FACTOR_COLUMNS = ["adj_factor"]

DEFAULT_REFERENCE_COLUMNS = [
    *DAILY_STATUS_COLUMNS,
    *ST_COLUMNS,
    *DAILY_BAR_COLUMNS,
    *ADJ_FACTOR_COLUMNS,
]

REFERENCE_SOURCE_NAME = "warehouse_clickhouse"
REFERENCE_STORE_SOURCE_NAME = "warehouse_parquet_store"

# Bundle column → (catalog dataset, catalog column). Nullability is read from the
# data-connector catalog so this loader and the warehouse cannot drift on which columns may
# legitimately be NULL (``high_limit`` on limit_exempt days, ``has_bar`` before 2008).
CATALOG_COLUMN_MAP: dict[str, tuple[str, str]] = {
    "paused": ("reference_status", "paused"),
    "has_bar": ("reference_status", "has_bar"),
    "is_st": ("reference_status", "is_st"),
    "high_limit": ("reference_status", "high_limit"),
    "low_limit": ("reference_status", "low_limit"),
    "pre_close": ("reference_status", "pre_close"),
    "limit_exempt": ("reference_status", "limit_exempt"),
    "close_raw": ("daily_bar", "close"),
    "open_raw": ("daily_bar", "open"),
    "adj_factor": ("adjustment_factor", "adj_factor"),
}

# Non-null in ``reference_status``: any of them present ⇔ the daily_status row exists.
# Coverage is anchored on these, never on nullable price columns.
STATUS_ANCHOR_COLUMNS = ("paused", "is_st", "limit_exempt")

# Below this share of panel rows carrying at least one reference value the join
# raises. The warehouse's status table is a complete listed-instrument × trading-day grid,
# so a daily panel is expected to match fully; lower it deliberately per config.
DEFAULT_MIN_MATCH_RATIO = 1.0


def maybe_join_reference_data(
    df: pd.DataFrame,
    config: dict[str, Any],
    *,
    date_col: str = "datetime",
    instrument_col: str = "instrument",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Optionally join daily reference columns onto a panel."""
    reference_cfg = dict(config.get("reference", {}) or {})
    source_name = _resolve_reference_source_name(reference_cfg)
    if not bool(reference_cfg.get("enabled", False)):
        return df, {"enabled": False, "rows_before": int(len(df)), "rows_after": int(len(df))}

    if df.empty:
        stats = {
            "enabled": True,
            "rows_before": 0,
            "rows_after": 0,
            "reference_columns": _resolve_reference_columns(reference_cfg),
            "source": source_name,
            "coverage": {},
            "tables": {},
        }
        return df.copy(), stats

    if date_col not in df.columns or instrument_col not in df.columns:
        raise ValueError(
            f"Reference join requires columns {date_col!r} and {instrument_col!r} in dataframe."
        )

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out["trade_date"] = out[date_col].dt.date

    instrument_format = _resolve_instrument_format(reference_cfg)
    resolver = resolve_vendor_code_resolver(config)
    unresolved_legacy_bse = require_legacy_bse_resolved(
        resolver, out[instrument_col], config=config
    )
    out["_vendor_join"] = resolver.resolve_series(out[instrument_col])
    resolve_collisions = describe_vendor_join_collisions(
        out, date_col=date_col, instrument_col=instrument_col
    )

    reference_columns = _resolve_reference_columns(reference_cfg)
    drop_before_merge = [
        col
        for col in ["wind_code", *reference_columns]
        if col in df.columns and col != instrument_col
    ]
    if drop_before_merge:
        out = out.drop(columns=[col for col in drop_before_merge if col in out.columns])
    out["wind_code"] = convert_symbol_series(
        out["_vendor_join"],
        target="wind",
        errors="raise",
    )

    reference_df, table_stats = load_reference_bundle(
        config,
        start_date=str(out["trade_date"].min()),
        end_date=str(out["trade_date"].max()),
        symbols=sorted(out["wind_code"].dropna().astype(str).unique().tolist()),
    )
    reference_df = _fill_missing_reference_columns(
        reference_df, reference_columns, source=source_name
    )

    join_cols = ["trade_date", "wind_code", *reference_columns]
    merged = out.merge(
        reference_df[join_cols],
        how="left",
        on=["trade_date", "wind_code"],
        validate="many_to_one",
    ).drop(columns=["_vendor_join"])
    matched_mask, matched_on = _matched_mask(merged, reference_columns, reference_cfg)

    matched_ratio = float(matched_mask.mean()) if len(matched_mask) else 0.0
    _require_match_ratio(
        merged,
        matched_mask=matched_mask,
        matched_ratio=matched_ratio,
        reference_cfg=reference_cfg,
        instrument_col=instrument_col,
    )

    if not bool(reference_cfg.get("keep_trade_date", False)):
        merged = merged.drop(columns=["trade_date"])

    stats = {
        "enabled": True,
        "source": source_name,
        "instrument_format": instrument_format,
        "vendor_code_map_size": int(resolver.size),
        "unresolved_legacy_bse": unresolved_legacy_bse,
        "resolve_collisions": resolve_collisions,
        "rows_before": int(len(df)),
        "rows_after": int(len(merged)),
        "reference_columns": reference_columns,
        "matched_rows": int(matched_mask.sum()),
        "matched_ratio": matched_ratio,
        "matched_on": matched_on,
        "min_match_ratio": _resolve_min_match_ratio(reference_cfg),
        "coverage": {
            col: {
                "non_null_rows": int(merged[col].notna().sum()),
                "coverage_ratio": float(merged[col].notna().mean()) if len(merged) else 0.0,
            }
            for col in reference_columns
        },
        "tables": table_stats,
    }
    return merged, stats


def load_reference_bundle(
    config: dict[str, Any],
    *,
    start_date: str,
    end_date: str,
    symbols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the configured reference bundle from either local files or ClickHouse tables."""
    reference_cfg = dict(config.get("reference", {}) or {})
    if reference_cfg.get("local_bundle_path"):
        return load_local_reference_bundle(
            config,
            start_date=start_date,
            end_date=end_date,
            symbols=symbols,
        )
    return load_warehouse_reference_bundle(
        config,
        start_date=start_date,
        end_date=end_date,
        symbols=symbols,
    )


def _join_adj_factor_enabled(reference_cfg: dict[str, Any]) -> bool:
    if "join_adj_factor" in reference_cfg:
        return bool(reference_cfg["join_adj_factor"])
    # Legacy key from the JoinQuant era; same meaning (join the adjustment factor table).
    return bool(reference_cfg.get("join_fq_factors", True))


def load_warehouse_reference_bundle(
    config: dict[str, Any],
    *,
    start_date: str,
    end_date: str,
    symbols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the warehouse reference tables and merge them by date and symbol.

    ``daily_status`` (tradability + raw limit prices, ``is_st`` lives in the same table),
    ``daily_bar`` (raw close for limit tests) and ``adj_factor`` are each optional via
    ``reference.join_daily_status`` / ``join_is_st`` / ``join_daily_bar`` / ``join_adj_factor``.
    """
    reference_cfg = dict(config.get("reference", {}) or {})
    join_status = bool(reference_cfg.get("join_daily_status", True))
    join_st = bool(reference_cfg.get("join_is_st", True))
    status_cols = [*(DAILY_STATUS_COLUMNS if join_status else []), *(ST_COLUMNS if join_st else [])]
    requested_columns = _resolve_reference_columns(reference_cfg)
    daily_bar_columns = [*DAILY_BAR_COLUMNS]
    if "open_raw" in requested_columns:
        daily_bar_columns.append("open_raw")
    table_plan = [
        ("daily_status", bool(status_cols), fetch_daily_status, status_cols),
        (
            "daily_bar",
            bool(reference_cfg.get("join_daily_bar", True)),
            fetch_daily_bar_open_close
            if "open_raw" in requested_columns
            else fetch_daily_bar_close,
            _dedupe_columns(daily_bar_columns),
        ),
        (
            "adj_factor",
            _join_adj_factor_enabled(reference_cfg),
            fetch_adj_factor,
            list(ADJ_FACTOR_COLUMNS),
        ),
    ]

    active_plan = [item for item in table_plan if item[1]]
    if not active_plan:
        raise ValueError("reference.enabled=true but no warehouse reference table is enabled.")

    source_config = _build_reference_source_config(config)
    merged: pd.DataFrame | None = None
    table_stats: dict[str, Any] = {}
    for table_name, _, fetch_fn, data_cols in active_plan:
        table_df = fetch_fn(
            source_config,
            start_date,
            end_date,
            symbols=symbols,
        )
        missing_keys = [col for col in JOIN_KEYS if col not in table_df.columns]
        if missing_keys:
            raise ValueError(
                f"Reference table {table_name!r} is missing join column(s) {missing_keys}; "
                f"got {sorted(table_df.columns)}."
            )
        keep_cols = [*JOIN_KEYS, *data_cols]
        slim_df = table_df[[col for col in keep_cols if col in table_df.columns]].copy()
        table_stats[table_name] = {
            "rows": int(len(slim_df)),
            "columns": [col for col in data_cols if col in slim_df.columns],
        }
        if table_df.attrs.get(PROVENANCE_ATTR):
            # Dataset / version / source / query digest of this pull (absent for
            # fixture-fed frames, which keeps recorded manifests comparable).
            table_stats[table_name]["provenance"] = table_df.attrs[PROVENANCE_ATTR]
        if slim_df.empty:
            # An empty table merges cleanly, so nothing downstream fails; the
            # tradability filter simply degrades to "everything is tradable".
            # Refuse here, where the table and window are still known.
            _handle_empty_table(
                reference_cfg,
                table_name=table_name,
                window=f"{start_date}..{end_date}",
                data_cols=data_cols,
            )
        if merged is None:
            merged = slim_df
            continue
        merged = merged.merge(
            slim_df,
            how="outer",
            on=JOIN_KEYS,
            validate="one_to_one",
        )

    if merged is None:
        merged = pd.DataFrame(columns=pd.Index(JOIN_KEYS))
    merged = merged.sort_values(JOIN_KEYS).reset_index(drop=True)
    assert merged is not None  # sort_values/reset_index are non-inplace; narrows type only
    return merged, table_stats


def load_local_reference_bundle(
    config: dict[str, Any],
    *,
    start_date: str,
    end_date: str,
    symbols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a local parquet/csv reference bundle with trade_date + wind_code keys."""
    reference_cfg = dict(config.get("reference", {}) or {})
    bundle_path_str = str(reference_cfg.get("local_bundle_path", "")).strip()
    if not bundle_path_str:
        raise ValueError("reference.local_bundle_path must be set when loading a local bundle.")

    bundle_path = Path(_resolve_relative_path(bundle_path_str, config))
    if not bundle_path.exists():
        raise ValueError(f"Local reference bundle does not exist: {bundle_path}")

    if bundle_path.suffix.lower() == ".csv":
        bundle = pd.read_csv(bundle_path)
    else:
        bundle = pd.read_parquet(bundle_path)

    if "wind_code" not in bundle.columns and "ts_code" in bundle.columns:
        bundle = bundle.rename(columns={"ts_code": "wind_code"})

    required_cols = {"trade_date", "wind_code"}
    missing_cols = sorted(required_cols - set(bundle.columns))
    if missing_cols:
        raise ValueError(
            "Local reference bundle must contain columns: trade_date, wind_code. "
            f"Missing: {', '.join(missing_cols)}"
        )

    out = bundle.copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.date
    out["wind_code"] = out["wind_code"].astype(str)

    start = pd.Timestamp(start_date).date()
    end = pd.Timestamp(end_date).date()
    out = out[(out["trade_date"] >= start) & (out["trade_date"] <= end)].copy()
    if symbols:
        normalized = {str(symbol).upper() for symbol in symbols}
        out = out[out["wind_code"].astype(str).str.upper().isin(normalized)].copy()

    duplicate_mask = out.duplicated(["trade_date", "wind_code"], keep=False)
    if duplicate_mask.any():
        sample = (
            out.loc[duplicate_mask, ["trade_date", "wind_code"]].head(5).to_dict(orient="records")
        )
        raise ValueError(f"Local reference bundle has duplicate keys: {sample}")

    requested_columns = _resolve_reference_columns(reference_cfg)
    out = _fill_missing_reference_columns(
        out, requested_columns, source=f"local_bundle:{bundle_path}"
    )

    if out.empty:
        _handle_empty_table(
            reference_cfg,
            table_name=f"local_bundle:{bundle_path}",
            window=f"{start_date}..{end_date}",
            data_cols=requested_columns,
        )

    keep_cols = _dedupe_columns(["trade_date", "wind_code", *requested_columns])
    out = out[keep_cols].sort_values(["trade_date", "wind_code"]).reset_index(drop=True)
    table_stats = {
        "local_bundle": {
            "rows": int(len(out)),
            "columns": [col for col in out.columns if col not in {"trade_date", "wind_code"}],
            "path": str(bundle_path),
        }
    }
    return out, table_stats


@cache
def _column_nullable(column: str) -> bool:
    """Nullability per the data-connector catalog; columns it does not know are nullable."""
    mapped = CATALOG_COLUMN_MAP.get(column)
    if mapped is None:
        return True
    dataset, catalog_column = mapped
    return bool(get_dataset_spec(dataset).column(catalog_column).nullable)


def _fill_missing_reference_columns(
    df: pd.DataFrame, requested: list[str], *, source: str
) -> pd.DataFrame:
    """Pad requested-but-absent nullable columns with NULL; refuse absent non-null ones.

    Padding a non-null column would let a bundle that lacks ``paused`` or ``is_st``
    pass the filter's column check while every flag it derives stays NULL.
    """
    missing = [col for col in requested if col not in df.columns]
    required_missing = [col for col in missing if not _column_nullable(col)]
    if required_missing:
        raise ValueError(
            f"Reference source {source!r} does not provide column(s) {required_missing}, "
            "which the data-connector catalog declares non-null; refusing to pad them with "
            "NULL. Provide them, or drop them from reference.columns and disable the "
            "trading_filter.drop_* that needs them."
        )
    out = df.copy()
    for col in missing:
        out[col] = pd.NA
    return out


def _status_join_enabled(reference_cfg: dict[str, Any]) -> bool:
    return bool(reference_cfg.get("join_daily_status", True)) or bool(
        reference_cfg.get("join_is_st", True)
    )


def _matched_mask(
    merged: pd.DataFrame, reference_columns: list[str], reference_cfg: dict[str, Any]
) -> tuple[pd.Series, str]:
    """Rows that count as covered, and what that judgement is anchored on.

    With the status table joined, coverage means "the daily_status row exists", read off
    the catalog's non-null status columns. Only when no status table is joined at all
    (e.g. adj_factor only) does any reference value count.
    """
    if _status_join_enabled(reference_cfg):
        anchors = [col for col in STATUS_ANCHOR_COLUMNS if col in reference_columns]
        if not anchors:
            raise ValueError(
                "reference.columns must include at least one of "
                f"{list(STATUS_ANCHOR_COLUMNS)} while join_daily_status / join_is_st is "
                "enabled, so coverage can be anchored on the daily_status row."
            )
        return merged[anchors].notna().all(axis=1), "daily_status_row"
    if not reference_columns:
        return pd.Series(False, index=merged.index), "any_reference_column"
    return merged[reference_columns].notna().any(axis=1), "any_reference_column"


def _handle_empty_table(
    reference_cfg: dict[str, Any],
    *,
    table_name: str,
    window: str,
    data_cols: list[str],
) -> None:
    """Raise (default) or warn (``reference.allow_empty_tables``) for a table with no rows."""
    message = (
        f"Reference table {table_name!r} returned no rows for {window}; reference columns "
        f"{data_cols} would be empty and any tradability filter relying on them inert. "
        "Check the window against the dataset's known_coverage in the data-connector "
        "catalog and the symbol list; set reference.allow_empty_tables=true to only warn."
    )
    if bool(reference_cfg.get("allow_empty_tables", False)):
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        return
    raise ValueError(message)


def _resolve_min_match_ratio(reference_cfg: dict[str, Any]) -> float:
    raw = reference_cfg.get("min_match_ratio", DEFAULT_MIN_MATCH_RATIO)
    ratio = float(DEFAULT_MIN_MATCH_RATIO if raw is None else raw)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"reference.min_match_ratio must be within [0, 1], got {ratio}.")
    return ratio


def _require_match_ratio(
    merged: pd.DataFrame,
    *,
    matched_mask: pd.Series,
    matched_ratio: float,
    reference_cfg: dict[str, Any],
    instrument_col: str,
) -> None:
    """Fail closed when too few panel rows received any reference value."""
    min_ratio = _resolve_min_match_ratio(reference_cfg)
    if len(matched_mask) == 0 or matched_ratio >= min_ratio:
        return
    unmatched = merged.loc[~matched_mask]
    by_instrument = unmatched[instrument_col].astype(str).value_counts()
    dates = pd.to_datetime(unmatched["trade_date"]).sort_values()
    raise ValueError(
        f"Reference join matched {matched_ratio:.4%} of panel rows "
        f"({int(matched_mask.sum())}/{len(matched_mask)}), below reference.min_match_ratio="
        f"{min_ratio}. Unmatched rows have no daily_status row and would pass every "
        "reference-based tradability filter. "
        f"Unmatched instruments (top 10 of {len(by_instrument)}): "
        f"{by_instrument.head(10).to_dict()}; unmatched dates span "
        f"{dates.iloc[0].date()}..{dates.iloc[-1].date()}. Check symbol conversion and "
        "the dataset's known_coverage, or lower reference.min_match_ratio deliberately."
    )


def _build_reference_source_config(config: dict[str, Any]) -> dict[str, Any]:
    """Source settings for dataset pulls: ClickHouse section plus the optional parquet store.

    The result is a config the readers accept as-is (``reference.dataset_store`` is
    carried through so a materialized store is honoured by every table pull).
    """
    store = resolve_dataset_store(config)
    clickhouse_cfg = {} if store is not None else resolve_clickhouse_config(config)
    if store is None and not clickhouse_cfg:
        raise ValueError(
            "Reference join requires ClickHouse settings or a materialized store. Provide "
            "one of: reference.highfreq_config_path, reference.clickhouse, top-level "
            "clickhouse, or reference.dataset_store."
        )
    source_config: dict[str, Any] = {"clickhouse": clickhouse_cfg}
    if store is not None:
        source_config["reference"] = {DATASET_STORE_KEY: str(store)}
    return source_config


def _resolve_relative_path(path_str: str, config: dict[str, Any]) -> str:
    return resolve_relative_path(path_str, config)


def _resolve_reference_columns(reference_cfg: dict[str, Any]) -> list[str]:
    requested = reference_cfg.get("columns") or []
    if requested:
        return [str(col) for col in requested]

    columns: list[str] = []
    if bool(reference_cfg.get("join_daily_status", True)):
        columns.extend(DAILY_STATUS_COLUMNS)
    if bool(reference_cfg.get("join_is_st", True)):
        columns.extend(ST_COLUMNS)
    if bool(reference_cfg.get("join_daily_bar", True)):
        columns.extend(DAILY_BAR_COLUMNS)
    if _join_adj_factor_enabled(reference_cfg):
        columns.extend(ADJ_FACTOR_COLUMNS)
    return columns or DEFAULT_REFERENCE_COLUMNS.copy()


def _resolve_reference_source_name(reference_cfg: dict[str, Any]) -> str:
    if reference_cfg.get("local_bundle_path"):
        return "local_bundle"
    if reference_cfg.get(DATASET_STORE_KEY):
        return REFERENCE_STORE_SOURCE_NAME
    return REFERENCE_SOURCE_NAME


def _dedupe_columns(columns: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for col in columns:
        if col in seen:
            continue
        deduped.append(col)
        seen.add(col)
    return deduped


def _resolve_instrument_format(reference_cfg: dict[str, Any]) -> SymbolFormat:
    fmt = str(reference_cfg.get("instrument_format", "qlib")).strip().lower()
    if fmt not in {"qlib", "wind", "joinquant"}:
        raise ValueError("reference.instrument_format must be one of: qlib, wind, joinquant.")
    return fmt  # type: ignore[return-value]


__all__ = [
    "ADJ_FACTOR_COLUMNS",
    "DAILY_BAR_COLUMNS",
    "DAILY_STATUS_COLUMNS",
    "DEFAULT_REFERENCE_COLUMNS",
    "REFERENCE_SOURCE_NAME",
    "REFERENCE_STORE_SOURCE_NAME",
    "ST_COLUMNS",
    "load_warehouse_reference_bundle",
    "load_local_reference_bundle",
    "load_reference_bundle",
    "maybe_join_reference_data",
]
