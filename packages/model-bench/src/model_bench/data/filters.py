"""Tradability filters: ST, suspension, new listing, and limit-up/down."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from model_bench.core.config_contract import LISTING_AGE_BASIS

from .listing_age import load_listing_age
from .reference import maybe_join_reference_data


def apply_trading_filters(
    df: pd.DataFrame,
    data_config: dict[str, Any],
    filter_config: dict[str, Any] | None = None,
    *,
    pipeline_config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Apply tradability filters on panel data.

    Filters supported:
    - ST
    - suspended
    - newly listed stocks
    - limit up/down days
    """
    cfg = filter_config or {}
    if not bool(cfg.get("enabled", False)):
        return df, {"enabled": False, "rows_before": int(len(df)), "rows_after": int(len(df))}

    _check_required_cols(df, ["datetime", "instrument", "close"])
    work_df = df.copy()
    work_df["datetime"] = pd.to_datetime(work_df["datetime"])
    work_df = work_df.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    flags_df, field_stats = _resolve_tradability_flags(
        work_df=work_df,
        data_config=data_config,
        filter_config=cfg,
        pipeline_config=pipeline_config,
    )
    if len(flags_df) != len(work_df):
        raise ValueError(
            "Tradability flags do not cover every panel row after the flag source join "
            f"(panel={len(work_df)}, flags={len(flags_df)}). "
            "maybe_join_reference_data must not drop instruments; "
            "fillna(False) would treat dropped mirror codes as tradable."
        )

    merged = work_df.merge(
        flags_df,
        how="left",
        on=["datetime", "instrument"],
        validate="one_to_one",
        indicator=True,
    )
    missing = merged["_merge"] != "both"
    if bool(missing.any()):
        sample = (
            merged.loc[missing, ["datetime", "instrument"]]
            .astype(str)
            .head(10)
            .to_dict(orient="records")
        )
        raise ValueError(
            "Tradability flags are missing for panel rows after the left merge "
            f"({int(missing.sum())} unmatched, sample={sample}). "
            "Do not fillna(False) these rows: that would mark dropped mirror codes tradable."
        )
    merged = merged.drop(columns=["_merge"])

    remove_mask = pd.Series(False, index=merged.index)
    reason_counts: dict[str, int] = {}

    if bool(cfg.get("drop_st", True)):
        st_mask = merged["is_st_flag"].fillna(False)
        remove_mask |= st_mask
        reason_counts["drop_st"] = int(st_mask.sum())

    if bool(cfg.get("drop_suspended", True)):
        suspended_mask = merged["is_suspended_flag"].fillna(False)
        remove_mask |= suspended_mask
        reason_counts["drop_suspended"] = int(suspended_mask.sum())

    if bool(cfg.get("drop_new_listing", True)):
        min_days = int(cfg.get("min_listed_days", 60))
        listed_days, left_censored, listing_source = load_listing_age(
            merged, data_config, field_stats["flag_source"], pipeline_config
        )
        below_threshold = listed_days < min_days
        unresolved = left_censored & below_threshold
        if unresolved.any():
            examples = (
                merged.loc[unresolved, ["instrument", "datetime"]]
                .assign(observed_sessions=listed_days[unresolved])
                .head(5)
                .to_dict(orient="records")
            )
            raise ValueError(
                f"New-listing filter cannot establish min_listed_days={min_days} for "
                f"{int(unresolved.sum())} rows with left-censored listing history in "
                f"{listing_source}. Use a provider with sufficient history or start the "
                f"panel later. Examples: {examples}"
            )
        new_listing_mask = ~left_censored & below_threshold
        field_stats["listing_age"] = {
            "basis": LISTING_AGE_BASIS,
            "source": listing_source,
            "left_censored_policy": "require_minimum_observed_sessions",
            "left_censored_rows": int(left_censored.sum()),
        }
        remove_mask |= new_listing_mask
        reason_counts["drop_new_listing"] = int(new_listing_mask.sum())

    if bool(cfg.get("drop_limit_up_down", True)):
        limit_mask = merged["is_limit_up_down_flag"].fillna(False)
        remove_mask |= limit_mask
        reason_counts["drop_limit_up_down"] = int(limit_mask.sum())

    filtered = merged.loc[~remove_mask].copy()
    filtered = filtered.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    stats = {
        "enabled": True,
        "rows_before": int(len(work_df)),
        "rows_after": int(len(filtered)),
        "rows_dropped": int(remove_mask.sum()),
        "drop_ratio": float(remove_mask.mean()) if len(remove_mask) else 0.0,
        "reason_counts": reason_counts,
        "field_stats": field_stats,
    }
    return filtered, stats


_UNUSABLE_FACTOR_COL = "_limit_factor_unusable"


def _resolve_tradability_flags(
    *,
    work_df: pd.DataFrame,
    data_config: dict[str, Any],
    filter_config: dict[str, Any],
    pipeline_config: dict[str, Any] | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = str(filter_config.get("flag_source", "qlib")).strip().lower()
    if source == "qlib":
        from qlib.data import D

        instruments: list[str] = sorted(work_df["instrument"].astype(str).unique().tolist())
        start_time = str(work_df["datetime"].min().date())
        end_time = str(work_df["datetime"].max().date())
        freq = str(data_config.get("freq", "day"))

        flags_df, field_stats = _load_tradability_flags_from_qlib(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
            config=filter_config,
            d_api=D,
        )
        # The query spans every panel instrument over the panel's whole date range, so an
        # instrument that is in the index for only part of the window comes back with flags
        # for dates the panel does not hold. Keep only the panel's keys; a panel row without
        # a flag still fails the coverage check in apply_trading_filters.
        panel_keys = work_df[["datetime", "instrument"]].drop_duplicates()
        rows_from_source = len(flags_df)
        flags_df = flags_df.merge(panel_keys, how="inner", on=["datetime", "instrument"])
        field_stats["flag_source"] = "qlib"
        field_stats["flag_rows_outside_panel"] = int(rows_from_source - len(flags_df))
        if _UNUSABLE_FACTOR_COL in flags_df.columns:
            unusable = flags_df[_UNUSABLE_FACTOR_COL].astype(bool)
            if bool(unusable.any()):
                sample = (
                    flags_df.loc[unusable, ["datetime", "instrument"]]
                    .astype(str)
                    .head(10)
                    .to_dict(orient="records")
                )
                raise ValueError(
                    f"{field_stats['factor_field']} is NaN, zero or infinite on "
                    f"{int(unusable.sum())} panel rows whose close and at least one limit price "
                    f"are present (sample={sample}). Without a usable factor the limit-up/down test cannot "
                    "un-adjust the close, and the row would pass as not at a limit."
                )
            flags_df = flags_df.drop(columns=[_UNUSABLE_FACTOR_COL])
        return flags_df, field_stats

    if source == "reference":
        if pipeline_config is None:
            raise ValueError(
                "trading_filter.flag_source=reference requires pipeline_config so reference "
                "tables can be loaded."
            )
        return _load_tradability_flags_from_reference(
            work_df=work_df,
            pipeline_config=pipeline_config,
            config=filter_config,
        )

    raise ValueError("trading_filter.flag_source must be one of: qlib, reference.")


def _load_tradability_flags_from_qlib(
    instruments: list[str],
    start_time: str,
    end_time: str,
    freq: str,
    config: dict[str, Any],
    d_api: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load tradability-related raw fields from qlib and compute boolean flags."""
    strict = bool(config.get("strict_field_check", False))
    eps = float(config.get("limit_epsilon", 1e-6))

    st_field = _pick_available_field(
        d_api=d_api,
        instruments=instruments,
        start_time=start_time,
        end_time=end_time,
        freq=freq,
        candidates=config.get("st_field_candidates", ["$is_st", "$st"]),
    )
    suspended_field = _pick_available_field(
        d_api=d_api,
        instruments=instruments,
        start_time=start_time,
        end_time=end_time,
        freq=freq,
        candidates=config.get("suspended_field_candidates", ["$paused", "$suspend", "$is_paused"]),
    )
    volume_field = _pick_available_field(
        d_api=d_api,
        instruments=instruments,
        start_time=start_time,
        end_time=end_time,
        freq=freq,
        candidates=config.get("volume_field_candidates", ["$volume", "$vol"]),
    )
    up_limit_field = _pick_available_field(
        d_api=d_api,
        instruments=instruments,
        start_time=start_time,
        end_time=end_time,
        freq=freq,
        candidates=config.get("up_limit_field_candidates", ["$up_limit", "$limit_up"]),
    )
    down_limit_field = _pick_available_field(
        d_api=d_api,
        instruments=instruments,
        start_time=start_time,
        end_time=end_time,
        freq=freq,
        candidates=config.get("down_limit_field_candidates", ["$down_limit", "$limit_down"]),
    )

    required_enabled_pairs = [
        ("drop_st", st_field, "ST field"),
        ("drop_suspended", suspended_field or volume_field, "suspension/volume field"),
        ("drop_limit_up_down", up_limit_field and down_limit_field, "up/down limit fields"),
    ]
    for flag_key, available, display in required_enabled_pairs:
        if bool(config.get(flag_key, True)) and not available and strict:
            raise ValueError(
                f"{display} is required but no candidate field found in qlib data. "
                f"Please adjust trading_filter.*_field_candidates in config."
            )

    field_map = {
        "st": st_field,
        "suspended": suspended_field,
        "volume": volume_field,
        "up_limit": up_limit_field,
        "down_limit": down_limit_field,
    }

    used_fields = [field for field in field_map.values() if field]
    if not used_fields:
        raise ValueError(
            "No tradability fields are available from qlib data. "
            "Please disable trading_filter or provide valid field candidates."
        )

    raw = d_api.features(
        instruments=instruments,
        fields=used_fields,
        start_time=start_time,
        end_time=end_time,
        freq=freq,
    )
    raw = _normalize_qlib_frame(raw)

    rename_map = {}
    for source in raw.columns:
        if source in {"datetime", "instrument"}:
            continue
        # qlib names each column by its field expression ("$volume"); the lookups below
        # use the bare name, so without the strip every flag silently stays False.
        normalized = source.split("__")[-1].lstrip("$")
        rename_map[source] = normalized
    raw = raw.rename(columns=rename_map)

    flags = raw[["datetime", "instrument"]].copy()
    flags["is_st_flag"] = False
    flags["is_suspended_flag"] = False
    flags["is_limit_up_flag"] = False
    flags["is_limit_down_flag"] = False
    flags["is_limit_up_down_flag"] = False

    if st_field:
        st_col = st_field.lstrip("$")
        if st_col in raw.columns:
            flags["is_st_flag"] = raw[st_col].fillna(0).astype(float) > 0

    if suspended_field:
        suspended_col = suspended_field.lstrip("$")
        if suspended_col in raw.columns:
            flags["is_suspended_flag"] = raw[suspended_col].fillna(0).astype(float) > 0
    elif volume_field:
        volume_col = volume_field.lstrip("$")
        if volume_col in raw.columns:
            flags["is_suspended_flag"] = raw[volume_col].fillna(0).astype(float) <= 0

    up_col = up_limit_field.lstrip("$") if up_limit_field else None
    down_col = down_limit_field.lstrip("$") if down_limit_field else None
    factor_field = None
    limit_close_source = None
    limit_fields_present = bool(
        up_col and down_col and up_col in raw.columns and down_col in raw.columns
    )
    # Only a run that filters on limits needs the raw close: with drop_limit_up_down off, the
    # limit flags are never read, so a source without a factor field must still work.
    if limit_fields_present and bool(config.get("drop_limit_up_down", True)):
        # Limit prices are raw exchange prices, as on the reference path. Qlib's $close is
        # adjusted (raw * $factor), so un-adjust it before comparing; never compare the
        # adjusted close with the limits directly.
        factor_field = _pick_available_field(
            d_api=d_api,
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
            candidates=config.get("factor_field_candidates", ["$factor"]),
        )
        if not factor_field:
            raise ValueError(
                "Limit-up/down test needs a raw-price close: qlib's $close is adjusted, and no "
                "adjustment factor field was found (trading_filter.factor_field_candidates). "
                "Limit prices must not be compared with the adjusted close."
            )
        price = _normalize_qlib_frame(
            d_api.features(
                instruments=instruments,
                fields=["$close", factor_field],
                start_time=start_time,
                end_time=end_time,
                freq=freq,
            )
        ).rename(columns={"$close": "_close_adj", factor_field: "_factor"})
        raw = raw.merge(
            price[["datetime", "instrument", "_close_adj", "_factor"]],
            how="left",
            on=["datetime", "instrument"],
            validate="one_to_one",
        )
        factor = raw["_factor"].astype(float)
        close_adj = raw["_close_adj"].astype(float)
        up_limit = raw[up_col].astype(float).round(2)
        down_limit = raw[down_col].astype(float).round(2)
        # A row whose close can be compared with a limit but whose factor cannot un-adjust the
        # close would otherwise pass as "not at a limit" without a trace. The upper and lower
        # tests run independently, so one finite limit is enough. Mark such rows here; the
        # caller refuses them once the flags are restricted to the panel's keys.
        comparable = np.isfinite(close_adj) & (np.isfinite(up_limit) | np.isfinite(down_limit))
        flags[_UNUSABLE_FACTOR_COL] = comparable & ~(np.isfinite(factor) & (factor > 0))
        # Qlib stores every field as float32, so close / factor lands up to ~1e-4 off the cent
        # (about 28% of rows miss by more than the default 1e-6 epsilon), and a float32 limit
        # such as 57.31 reads back as 57.310001. A-share prices move in 0.01 steps, so round
        # both sides to the cent before comparing.
        close = (close_adj / factor.where(factor > 0)).round(2)
        limit_close_source = f"qlib.$close/{factor_field}, rounded to 0.01"
        # A NaN close or limit (suspended or limit-exempt days) never flags.
        flags["is_limit_up_flag"] = np.abs(close - up_limit) <= eps
        flags["is_limit_down_flag"] = np.abs(close - down_limit) <= eps
        flags["is_limit_up_down_flag"] = flags["is_limit_up_flag"] | flags["is_limit_down_flag"]

    field_stats = {
        "flag_source": "qlib",
        "st_field": st_field,
        "suspended_field": suspended_field,
        "volume_field": volume_field,
        "up_limit_field": up_limit_field,
        "down_limit_field": down_limit_field,
        "factor_field": factor_field,
        "limit_close_source": limit_close_source,
    }
    return flags, field_stats


def _load_tradability_flags_from_reference(
    *,
    work_df: pd.DataFrame,
    pipeline_config: dict[str, Any],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    eps = float(config.get("limit_epsilon", 1e-6))

    reference_df, reference_stats = maybe_join_reference_data(
        work_df,
        pipeline_config,
        date_col="datetime",
        instrument_col="instrument",
    )
    reference_df = reference_df.copy()

    required_columns: list[tuple[str, str]] = []
    if bool(config.get("drop_st", True)):
        required_columns.append(("is_st", "reference is_st field"))
    if bool(config.get("drop_suspended", True)):
        required_columns.append(("paused", "reference paused field"))
    if bool(config.get("drop_limit_up_down", True)):
        required_columns.extend(
            [
                ("high_limit", "reference high_limit field"),
                ("low_limit", "reference low_limit field"),
            ]
        )

    # Unlike the qlib path there is no field discovery here: the columns are exactly
    # what reference.columns asked for, so a missing one is a config error, and a
    # filter that is enabled but has no column would silently drop nothing.
    # trading_filter.strict_field_check does not relax this.
    missing_required = [label for col, label in required_columns if col not in reference_df.columns]
    if missing_required:
        raise ValueError(
            "Reference tradability fields are required but missing: "
            + ", ".join(missing_required)
            + ". Add them to reference.columns or disable the corresponding trading_filter.drop_*."
        )

    flags = reference_df[["datetime", "instrument"]].copy()
    flags["is_st_flag"] = False
    flags["is_suspended_flag"] = False
    flags["is_limit_up_flag"] = False
    flags["is_limit_down_flag"] = False
    flags["is_limit_up_down_flag"] = False

    if "is_st" in reference_df.columns:
        flags["is_st_flag"] = _coerce_bool_flag(reference_df["is_st"])

    if "paused" in reference_df.columns:
        flags["is_suspended_flag"] = _coerce_bool_flag(reference_df["paused"])
    if "has_bar" in reference_df.columns:
        # Tushare suspend_d is not one row per day, so `paused` misses long suspensions;
        # a day without a bar is not tradable either. NULL has_bar (uncovered) stays unknown.
        no_bar = _coerce_false_flag(reference_df["has_bar"])
        flags["is_suspended_flag"] = flags["is_suspended_flag"] | no_bar

    limit_close_source = None
    if "high_limit" in reference_df.columns and "low_limit" in reference_df.columns:
        # Limit prices are raw exchange prices; compare against a raw close.
        # Prefer the raw close shipped with the reference bundle; fall back to
        # un-adjusting the panel close with the qlib factor; never compare the
        # adjusted panel close directly.
        close, limit_close_source = _raw_close_for_limit_test(reference_df)
        high_limit = pd.to_numeric(reference_df["high_limit"], errors="coerce")
        low_limit = pd.to_numeric(reference_df["low_limit"], errors="coerce")
        # NaN limits (limit_exempt days, suspended days) never flag: comparisons with NaN are False.
        flags["is_limit_up_flag"] = np.abs(close - high_limit) <= eps
        flags["is_limit_down_flag"] = np.abs(close - low_limit) <= eps
        flags["is_limit_up_down_flag"] = flags["is_limit_up_flag"] | flags["is_limit_down_flag"]

    field_stats = {
        "flag_source": "reference",
        "limit_close_source": limit_close_source,
        "reference_columns": [
            col
            for col in [
                "paused",
                "has_bar",
                "is_st",
                "high_limit",
                "low_limit",
                "pre_close",
                "limit_exempt",
                "close_raw",
                "adj_factor",
            ]
            if col in reference_df.columns
        ],
        "reference_match_ratio": float(reference_stats.get("matched_ratio", 0.0)),
        "reference_matched_rows": int(reference_stats.get("matched_rows", 0)),
    }
    return flags, field_stats


def _raw_close_for_limit_test(reference_df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Return a raw-price close series and the name of where it came from."""
    if "close_raw" in reference_df.columns and reference_df["close_raw"].notna().any():
        return pd.to_numeric(reference_df["close_raw"], errors="coerce"), "reference.close_raw"
    close = pd.to_numeric(reference_df["close"], errors="coerce")
    if "factor" in reference_df.columns and reference_df["factor"].notna().any():
        factor = pd.to_numeric(reference_df["factor"], errors="coerce")
        return close / factor.where(factor > 0), "panel.close/factor"
    raise ValueError(
        "Limit-up/down test needs a raw-price close: enable reference.join_daily_bar "
        "(close_raw from instrument_daily_bar) or carry a `factor` column in the panel. "
        "The panel `close` is adjusted and must not be compared with raw limit prices."
    )


def _coerce_false_flag(series: pd.Series) -> pd.Series:
    """True where the value is an explicit False/0; NULL and True stay False."""
    numeric = pd.to_numeric(series, errors="coerce")
    explicit_false = numeric.notna() & (numeric.astype(float) == 0)
    remaining = numeric.isna() & series.notna()
    if remaining.any():
        text = series.astype(str).str.strip().str.lower()
        explicit_false = explicit_false | (remaining & text.isin({"false", "f", "n", "no", "0"}))
    return explicit_false


def _pick_available_field(
    d_api: Any,
    instruments: list[str],
    start_time: str,
    end_time: str,
    freq: str,
    candidates: list[str],
) -> str | None:
    """Pick first qlib field candidate that can be fetched successfully."""
    sample_instruments = instruments[: min(20, len(instruments))]
    for field in candidates:
        try:
            probe = d_api.features(
                instruments=sample_instruments,
                fields=[field],
                start_time=start_time,
                end_time=end_time,
                freq=freq,
            )
            if probe is not None and not probe.empty:
                return field
        except Exception:
            continue
    return None


def _normalize_qlib_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Reset index and flatten qlib columns to plain strings."""
    if df is None or df.empty:
        raise ValueError("Fetched tradability dataframe is empty.")
    out = df.reset_index()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [
            "__".join([str(level) for level in col if str(level) != ""]).strip("_")
            for col in out.columns
        ]
    else:
        out.columns = [str(col) for col in out.columns]
    out["datetime"] = pd.to_datetime(out["datetime"])
    out["instrument"] = out["instrument"].astype(str)
    return out


def _coerce_bool_flag(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    bool_mask = numeric.fillna(0).astype(float) > 0

    remaining = numeric.isna()
    if remaining.any():
        text = series.astype(str).str.strip().str.lower()
        truthy = text.isin({"true", "t", "y", "yes"})
        bool_mask = bool_mask | (remaining & truthy)

    return bool_mask


def _check_required_cols(df: pd.DataFrame, required_cols: list[str]) -> None:
    """Raise clear error when required columns are missing."""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError("Missing required columns for trading filters: " + ", ".join(missing))
