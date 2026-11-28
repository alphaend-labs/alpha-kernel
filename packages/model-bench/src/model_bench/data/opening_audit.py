"""Cross-check frozen daily opens against archived Wind opening snapshots.

This audit verifies values and event clocks, not historical publication/reception,
pre-open status, or the feasibility of filling at the observed opening price.
It never changes the reference panel or certifies market-open availability.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from model_bench.core.symbols import convert_symbol_series

KEY = ["datetime", "instrument"]
OBSERVATION_FIELDS = [
    "wind_code",
    "trade_date",
    "first_raw_time",
    "last_raw_time",
    "open_prices",
    "pre_closes",
    "observations",
    "source_batches",
    "source_files",
    "first_ingested_at",
    "last_ingested_at",
]


def _keys(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    result = frame.copy()
    if not set(KEY).issubset(result):
        raise ValueError(f"{label} requires datetime/instrument.")
    dates = pd.to_datetime(result["datetime"], errors="raise")
    if dates.dt.tz is not None or dates.isna().any() or not dates.eq(dates.dt.normalize()).all():
        raise ValueError(f"{label} requires non-null, timezone-naive session dates at midnight.")
    result["datetime"] = dates
    if (
        result["instrument"].isna().any()
        or not result["instrument"].map(lambda v: isinstance(v, str) and bool(v.strip())).all()
    ):
        raise ValueError(f"{label} requires nonempty instrument strings.")
    if result.duplicated(KEY).any():
        raise ValueError(f"{label} contains duplicate keys.")
    return result


def _integers(values: Any) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple, np.ndarray)):
        return ()
    if not len(values) or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v <= 0 for v in values
    ):
        return ()
    return tuple(sorted(set(int(v) for v in values)))


def _source_ids(values: Any) -> bool:
    return (
        isinstance(values, (list, tuple, np.ndarray))
        and len(values) > 0
        and all(isinstance(v, str) and bool(v.strip()) for v in values)
    )


def audit_wind_opening_snapshots(
    execution_panel: pd.DataFrame,
    reference_panel: pd.DataFrame,
    observations: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit one aggregate per vendor code/session, preserving all execution keys.

    Aggregates must include ALL positive open_price observations from 09:15 up to
    strictly before 09:30, with groupUniqArray(open_price/pre_close), min/max(raw_time), count(),
    source batches/files and min/max ingestion times. Wind prices are integers
    scaled by 1e4. A positive open before 09:25 is rejected. Conflicting opens are
    rejected even when one equals the daily value. Identical repeated snapshots
    may be aggregated; their count is retained. Ingestion time is provenance only.

    Wind snapshot clocks are truncated to seconds. The 09:30:00 snapshot can
    already contain continuous-auction trades, so it cannot certify an auction
    price known before 09:30. Both clock extrema must satisfy the strict cutoff.

    A match means the daily value agrees with the archived event observation.
    The caller must freeze and hash its query, inputs and outputs separately.
    """
    keys = _keys(execution_panel[KEY], "Execution panel")
    if keys.empty:
        raise ValueError("Execution panel must be nonempty.")
    reference = _keys(reference_panel, "Reference panel")
    if "open_raw" not in reference:
        raise ValueError("Reference panel requires open_raw.")
    if not set(OBSERVATION_FIELDS).issubset(observations):
        raise ValueError("Opening observations are missing required aggregate fields.")
    observed = observations[OBSERVATION_FIELDS].copy()
    observed["instrument"] = convert_symbol_series(
        observed["wind_code"], target="qlib", errors="raise"
    )
    observed["datetime"] = pd.to_datetime(observed["trade_date"], errors="raise")
    observed = _keys(observed, "Opening observations")
    observed["_open_values"] = observed["open_prices"].map(_integers)
    observed["_pre_close_values"] = observed["pre_closes"].map(_integers)
    observed["observed_open_raw"] = observed["_open_values"].map(
        lambda values: values[0] / 10000 if len(values) == 1 else np.nan
    )
    observed["observed_pre_close"] = observed["_pre_close_values"].map(
        lambda values: values[0] / 10000 if len(values) == 1 else np.nan
    )
    clock = pd.to_numeric(observed["first_raw_time"], errors="coerce").astype("float64")
    last_clock = pd.to_numeric(observed["last_raw_time"], errors="coerce").astype("float64")
    clock_valid = (
        clock.notna()
        & clock.mod(1).eq(0)
        & clock.between(92500000, 93000000, inclusive="left")
        & last_clock.notna()
        & last_clock.mod(1).eq(0)
        & last_clock.ge(clock)
        & last_clock.lt(93000000)
        & ((last_clock // 100000) % 100).lt(60)
        & ((last_clock // 1000) % 100).lt(60)
        & ((clock // 100000) % 100).lt(60)
        & ((clock // 1000) % 100).lt(60)
    )
    count = pd.to_numeric(observed["observations"], errors="coerce").astype("float64")
    observed["_valid"] = (
        clock_valid
        & count.gt(0)
        & count.mod(1).eq(0)
        & observed["source_batches"].map(_source_ids)
        & observed["source_files"].map(_source_ids)
        & observed["_open_values"].map(bool)
    )
    observed["_conflict"] = observed["_open_values"].map(len).gt(1)
    millis = (
        (clock // 10000000) * 3600000
        + ((clock // 100000) % 100) * 60000
        + ((clock // 1000) % 100) * 1000
        + clock % 1000
    )
    observed["opening_event_time"] = observed["datetime"].dt.tz_localize(
        "Asia/Shanghai"
    ) + pd.to_timedelta(millis.where(clock_valid), unit="ms")
    ref_fields = [
        *KEY,
        "open_raw",
        *[c for c in ["pre_close", "paused", "has_bar"] if c in reference],
    ]
    result = keys.merge(
        reference[ref_fields], on=KEY, how="left", validate="one_to_one", indicator="_reference"
    ).merge(
        observed.drop(columns=["_open_values", "_pre_close_values"]),
        on=KEY,
        how="left",
        validate="one_to_one",
        indicator="_observation",
    )
    reference_price = pd.to_numeric(result["open_raw"], errors="coerce").astype("float64")
    positive_reference = np.isfinite(reference_price) & reference_price.gt(0)
    # Tolerance covers float representation only, far below Wind's 0.0001 tick scale.
    equal = (reference_price - result["observed_open_raw"]).abs().le(1e-8)
    result["opening_crosscheck"] = np.select(
        [
            result["_reference"].eq("left_only"),
            result["_observation"].eq("left_only"),
            ~result["_valid"].eq(True),
            result["_conflict"].eq(True),
            ~positive_reference,
            ~equal,
        ],
        [
            "missing_reference",
            "missing_observation",
            "invalid_observation",
            "conflicting_observation",
            "reference_open_missing",
            "price_mismatch",
        ],
        default="matched",
    )
    result["reference_open_valid"] = positive_reference
    if "pre_close" in result:
        result["pre_close_matches"] = (
            (pd.to_numeric(result["pre_close"], errors="coerce") - result["observed_pre_close"])
            .abs()
            .le(1e-8)
        )
    result = result.drop(columns=["_reference", "_observation", "_valid", "_conflict"])
    result = result.sort_values(KEY).reset_index(drop=True)
    counts = result["opening_crosscheck"].value_counts().to_dict()
    valid_matches = result["opening_crosscheck"].eq("matched")
    summary = {
        "artifact_spec": "wind_opening_crosscheck/v2",
        "execution_keys": len(keys),
        "execution_dates": int(keys["datetime"].nunique()),
        "execution_instruments": int(keys["instrument"].nunique()),
        "reference_open_valid_keys": int(positive_reference.sum()),
        "matched_keys": int(valid_matches.sum()),
        "status_counts": {str(k): int(v) for k, v in counts.items()},
        "observation_cutoff": "strictly before 09:30:00 Asia/Shanghai",
        "earliest_accepted_event": "09:25:00 Asia/Shanghai",
        "price_scale": 10000,
        "absolute_float_tolerance": 1e-8,
        "claim": "daily_open_value_agrees_with_archived_opening_event",
        "aggregate_completeness_verified": False,
        "market_open_verified": False,
        "status_and_limits_verified": False,
        "system_reception_verified": False,
        "limitation": (
            "Event clocks and backfill ingestion timestamps do not establish historical "
            "publication/reception, pre-open suspension/limit versions or same-price fill feasibility. "
            "Missing observations do not prove suspension. Partial-day coverage needs per-key checks."
        ),
    }
    # Report rows must not inherit callers' assertions about source availability.
    result.attrs.clear()
    return result, summary
