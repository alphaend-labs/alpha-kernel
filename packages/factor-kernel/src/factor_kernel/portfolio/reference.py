"""Daily reference-status joins for execution panels.

The public Qlib feature surface contains prices and volume but does not carry the
exchange status needed to decide whether a daily order can execute.  This module
keeps that status join explicit and fail-closed when callers opt into the
required reference mode.  The legacy mode remains available for historical
runs that intentionally reproduce the old Qlib-compatible behaviour.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .common import coerce_bool

REFERENCE_COLUMNS = (
    "paused",
    "has_bar",
    "is_st",
    "high_limit",
    "low_limit",
    "pre_close",
    "limit_exempt",
    "limit_exempt_basis",
    "close_raw",
    "open_raw",
    "adj_factor",
)
STATUS_ANCHOR_COLUMNS = ("paused", "is_st", "limit_exempt")
REFERENCE_MODES = frozenset({"legacy", "optional", "required"})
LIMIT_EXEMPT_BY_BASIS = {
    "vendor_sentinel": True,
    "listing_rule": True,
    "bar_breach": True,
    "none_bar_checked": False,
    "none_unchecked": False,
}
LIMIT_BASIS_POLICY = "causal_limit_basis_pairs/v1"


class CausalReferenceValidationError(ValueError):
    """Rejected execution rows, retaining the complete execution denominator."""

    def __init__(
        self, issues: pd.DataFrame, summary: dict[str, Any], *, context: str = "limit_exempt_basis"
    ):
        self.issues = issues.copy()
        self.summary = summary
        sample = issues.head(8).astype("string").fillna("<missing>").to_dict("records")
        super().__init__(
            f"causal_open {context} rejected before orders: {summary}; samples={sample}"
        )


def _limit_basis_checks(panel: pd.DataFrame) -> pd.DataFrame:
    """Separate producer lineage, pair consistency and daily gate eligibility.

    A successful same-day bar audit never establishes pre-open availability.
    It also does not change the ordinary limit decision when exemption is false.
    """
    basis = (
        panel["limit_exempt_basis"].astype("string")
        if "limit_exempt_basis" in panel
        else pd.Series(pd.NA, index=panel.index, dtype="string")
    )
    exempt = _reference_bool(panel.get("limit_exempt"), index=panel.index)
    known = basis.isin(LIMIT_EXEMPT_BY_BASIS)
    expected = basis.map(LIMIT_EXEMPT_BY_BASIS).astype("boolean")
    consistent = known & exempt.notna() & exempt.eq(expected).fillna(False)
    reason = pd.Series("", index=panel.index, dtype="string")
    reason.loc[~known] = "unknown_basis"
    reason.loc[basis.isna() | basis.eq("").fillna(False)] = "missing_basis"
    reason.loc[known & exempt.isna()] = "invalid_boolean"
    reason.loc[known & exempt.notna() & ~consistent] = "inconsistent_pair"
    reason.loc[consistent & basis.eq("bar_breach").fillna(False)] = "posterior_exemption"
    return pd.DataFrame(
        {
            "known_basis": known,
            "pair_consistent": consistent,
            "causal_eligible": reason.eq(""),
            "reason": reason,
        },
        index=panel.index,
    )


def _causal_validation_summary(
    panel: pd.DataFrame,
    reasons: pd.Series,
    *,
    context: str,
    reason_counting: str = "one primary reason per execution row at this validation stage",
) -> dict[str, Any]:
    rejected = reasons.ne("")
    return {
        "policy": LIMIT_BASIS_POLICY,
        "validation_stage": context,
        "execution_rows": len(panel),
        "eligible_rows": int((~rejected).sum()),
        "rejected_rows": int(rejected.sum()),
        "reason_counts": reasons.loc[rejected].value_counts().to_dict(),
        "reason_counting": reason_counting,
        "availability_verified": False,
    }


def _reject_causal_rows(
    panel: pd.DataFrame,
    reasons: pd.Series,
    *,
    context: str,
    reason_counting: str = "one primary reason per execution row at this validation stage",
) -> None:
    """Report all failing keys at the first validation stage, with a full denominator."""
    rejected = reasons.ne("")
    issues = panel.loc[rejected, ["datetime", "instrument"]].copy()
    for column in ("limit_exempt_basis", "limit_exempt"):
        issues[column] = panel.loc[rejected, column] if column in panel else pd.NA
    issues["reason"] = reasons.loc[rejected]
    raise CausalReferenceValidationError(
        issues,
        _causal_validation_summary(
            panel, reasons, context=context, reason_counting=reason_counting
        ),
        context=context,
    )


def _require_causal_limit_basis(panel: pd.DataFrame) -> dict[str, Any]:
    checks = _limit_basis_checks(panel)
    reasons = checks["reason"]
    if reasons.ne("").any():
        _reject_causal_rows(
            panel,
            reasons,
            context="limit_exempt_basis",
            reason_counting="one primary reason per execution row",
        )
    return _causal_validation_summary(
        panel,
        reasons,
        context="limit_exempt_basis",
        reason_counting="one primary reason per execution row",
    )


def prepare_reference_panel(
    execution_panel_df: pd.DataFrame,
    reference_frame: pd.DataFrame | None = None,
    *,
    mode: str = "legacy",
    limit_gate_mode: str = "legacy_close",
    min_match_ratio: float = 1.0,
    limit_tolerance: float = 1.0e-8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join and derive execution flags from a daily reference-status frame.

    legacy preserves the historical Qlib-derived flags when no reference
    frame is supplied.  optional joins a supplied frame but permits a
    missing/partial frame.  required requires a complete status join and
    refuses unknown status or limit cells instead of turning them into
    tradable defaults.
    """
    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in REFERENCE_MODES:
        raise ValueError("reference mode must be one of: legacy, optional, required.")
    normalized_gate_mode = str(limit_gate_mode).strip().lower()
    if normalized_gate_mode not in {"legacy_close", "causal_open"}:
        raise ValueError("limit_gate_mode must be one of: legacy_close, causal_open.")
    if normalized_gate_mode == "causal_open" and normalized_mode != "required":
        raise ValueError("limit_gate_mode='causal_open' requires reference mode='required'.")
    ratio = float(min_match_ratio)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("reference_min_match_ratio must be within [0, 1].")
    if normalized_gate_mode == "causal_open" and ratio != 1.0:
        raise ValueError(
            "reference_min_match_ratio must be exactly 1.0 when limit_gate_mode='causal_open'."
        )
    tolerance = float(limit_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("reference limit_tolerance must be non-negative and finite.")

    if not isinstance(execution_panel_df, pd.DataFrame):
        raise TypeError("execution_panel_df must be a pandas DataFrame.")
    work = execution_panel_df.copy()
    if "trade_date" in work.columns and "datetime" not in work.columns:
        work = work.rename(columns={"trade_date": "datetime"})
    if "wind_code" in work.columns and "instrument" not in work.columns:
        work = work.rename(columns={"wind_code": "instrument"})
    if "raw_close" in work.columns and "close_raw" not in work.columns:
        work = work.rename(columns={"raw_close": "close_raw"})
    required = {"datetime", "instrument"}
    if missing := required.difference(work.columns):
        raise ValueError(f"Execution panel missing columns: {sorted(missing)}")
    work["datetime"] = pd.to_datetime(work["datetime"], errors="raise")
    work["instrument"] = work["instrument"].astype(str).str.strip()

    inline_columns = [column for column in REFERENCE_COLUMNS if column in work.columns]
    inline_reference = None
    inline_source = reference_frame is None and bool(inline_columns)
    execution_close_raw = work["close_raw"].copy() if "close_raw" in work.columns else None
    execution_open_raw = work["open_raw"].copy() if "open_raw" in work.columns else None
    if inline_source:
        inline_reference = work[["datetime", "instrument", *inline_columns]].copy()
        reference_frame = inline_reference

    if reference_frame is None:
        if normalized_mode == "required":
            if normalized_gate_mode == "causal_open":
                _reject_causal_rows(
                    work,
                    pd.Series("missing_reference", index=work.index),
                    context="reference coverage",
                )
            raise ValueError(
                "reference mode=required needs a reference frame containing daily status."
            )
        stats = {
            "mode": normalized_mode,
            "enabled": False,
            "source": None,
            "matched_rows": 0,
            "total_rows": int(len(work)),
            "matched_ratio": 0.0 if len(work) else 1.0,
            "min_match_ratio": ratio,
            "missing_rows": int(len(work)),
            "unknown_status_rows": int(len(work)),
            "unknown_limit_rows": int(len(work)),
            "fallback_rows": int(len(work)),
            "coverage": _build_field_audit(work, field_sources=dict.fromkeys(REFERENCE_COLUMNS)),
            "field_sources": dict.fromkeys(REFERENCE_COLUMNS),
            "price_basis": None,
            "flag_fallback_rows": dict.fromkeys(
                ("is_suspended_flag", "is_st_flag", "is_limit_up_flag", "is_limit_down_flag"),
                int(len(work)),
            ),
            "execution_panel_source": work.attrs.get("source") or work.attrs.get("provenance"),
        }
        return work, stats

    normalized_reference, source = normalize_reference_frame(reference_frame)
    reference_columns = [
        column for column in REFERENCE_COLUMNS if column in normalized_reference.columns
    ]
    if not reference_columns:
        raise ValueError(
            "reference frame must provide at least one supported field: "
            + ", ".join(REFERENCE_COLUMNS)
        )

    # Explicit reference fields are authoritative. Remove every same-named
    # execution-panel field before the join so required mode cannot silently
    # borrow stale Qlib values. close_raw is the one allowed observation
    # fallback when the reference source provides status/limits but no raw close.
    drop_columns = [column for column in REFERENCE_COLUMNS if column in work.columns]
    if drop_columns:
        work = work.drop(columns=drop_columns)
    execution_observation_fields: set[str] = set()
    if (
        not inline_source
        and "close_raw" not in reference_columns
        and execution_close_raw is not None
    ):
        work["close_raw"] = execution_close_raw
        execution_observation_fields.add("close_raw")
    if not inline_source and "open_raw" not in reference_columns and execution_open_raw is not None:
        work["open_raw"] = execution_open_raw
        execution_observation_fields.add("open_raw")
    field_sources = {
        column: (
            "inline_execution_panel"
            if inline_source and column in reference_columns
            else "reference_frame"
            if column in reference_columns
            else "execution_panel"
            if column in execution_observation_fields
            else None
        )
        for column in REFERENCE_COLUMNS
    }
    joined = work.merge(
        normalized_reference[["datetime", "instrument", *reference_columns, "__reference_row"]],
        how="left",
        on=["datetime", "instrument"],
        validate="many_to_one",
        indicator="__reference_merge",
    )
    matched = joined["__reference_merge"].eq("both")
    matched_ratio = float(matched.mean()) if len(joined) else 1.0
    if normalized_gate_mode == "causal_open" and (~matched).any():
        _reject_causal_rows(
            joined,
            pd.Series("", index=joined.index).mask(~matched, "missing_reference"),
            context="reference coverage",
        )
    if normalized_mode == "required" and matched_ratio < ratio:
        missing = joined.loc[~matched, ["datetime", "instrument"]].head(8)
        sample = ", ".join(
            f"{row.instrument}@{pd.Timestamp(row.datetime).date().isoformat()}"
            for row in missing.itertuples(index=False)
        )
        raise ValueError(
            f"reference coverage {matched_ratio:.4%} is below min_match_ratio={ratio:.4f}; "
            f"missing reference rows: {sample or 'none'}"
        )

    joined = joined.drop(columns=["__reference_merge", "__reference_row"])
    basis_validation = None
    if normalized_gate_mode == "causal_open":
        # Validate the rows actually consumed, after the authoritative left join.
        # Unrelated reference rows cannot alter this execution universe.
        basis_validation = _require_causal_limit_basis(joined)
    joined, derived = derive_reference_flags(
        joined,
        mode=normalized_mode,
        limit_gate_mode=normalized_gate_mode,
        limit_tolerance=tolerance,
    )
    coverage = _build_field_audit(
        joined,
        field_sources=field_sources,
        limit_gate_mode=normalized_gate_mode,
    )
    execution_reference_manifest = reference_frame.attrs.get("execution_reference", {})
    # Caller attrs are informational metadata, not temporal evidence. The
    # dedicated post-open endpoint validates pinned field facts instead (internal #333).
    availability_verified = False
    stats = {
        "mode": normalized_mode,
        "enabled": True,
        "source": source,
        "limit_gate_mode": normalized_gate_mode,
        "input_manifest": execution_reference_manifest,
        "timing": {
            "limit_observation": (
                "market_open_raw" if normalized_gate_mode == "causal_open" else "daily_close_raw"
            ),
            "has_bar_observation": "daily_bar_existence",
            "market_open_causal": normalized_gate_mode == "causal_open",
            "availability_verified": availability_verified,
            "limitation": (
                None
                if availability_verified
                else (
                    "Causal gate uses open_raw, but source availability at market open is "
                    "unverified; see internal issue #333."
                    if normalized_gate_mode == "causal_open"
                    else "Daily observations do not prove market-open availability; see internal issue #333."
                )
            ),
        },
        "matched_rows": int(matched.sum()),
        "total_rows": int(len(joined)),
        "matched_ratio": matched_ratio,
        "min_match_ratio": ratio,
        "missing_rows": int((~matched).sum()),
        "unknown_status_rows": int(derived["unknown_status_rows"]),
        "unknown_limit_rows": int(derived["unknown_limit_rows"]),
        "fallback_rows": int(derived["fallback_rows"]),
        "coverage": coverage,
        "field_sources": field_sources,
        "execution_panel_source": work.attrs.get("source") or work.attrs.get("provenance"),
        "price_basis": "raw",
        "flag_fallback_rows": derived["flag_fallback_rows"],
        "derived_flags": {
            "suspended_from_paused_or_no_bar": int(derived["suspended_from_status_rows"]),
            "paused": int(derived["paused_rows"]),
            "no_bar": int(derived["no_bar_rows"]),
            "paused_and_no_bar": int(derived["paused_and_no_bar_rows"]),
            "limit_up": int(derived["limit_up_rows"]),
            "limit_down": int(derived["limit_down_rows"]),
        },
    }
    if basis_validation is not None:
        stats["limit_basis_validation"] = basis_validation
    joined.attrs.update(work.attrs)
    joined.attrs["reference_manifest"] = stats
    return joined, stats


def _build_field_audit(
    panel: pd.DataFrame,
    *,
    field_sources: dict[str, str | None],
    limit_gate_mode: str = "legacy_close",
) -> dict[str, dict[str, int | float | str | None]]:
    """Keep missing cells distinct from missing inputs needed by execution."""
    audit: dict[str, dict[str, int | float | str | None]] = {}
    status_fields = set((*STATUS_ANCHOR_COLUMNS, "has_bar"))
    gate_price_field = "open_raw" if limit_gate_mode == "causal_open" else "close_raw"
    price_fields = {"high_limit", "low_limit", gate_price_field}
    status = {
        column: _reference_bool(panel.get(column), index=panel.index) for column in status_fields
    }
    suspended = (status["paused"].eq(True) | status["has_bar"].eq(False)).fillna(False)
    exempt = status["limit_exempt"].fillna(False)
    limits_required = ~(suspended | exempt)
    prices = {
        column: pd.to_numeric(panel[column], errors="coerce").astype(float)
        if column in panel
        else pd.Series(np.nan, index=panel.index)
        for column in (
            "high_limit",
            "low_limit",
            "close_raw",
            "open_raw",
            "pre_close",
            "adj_factor",
        )
    }
    inverted = prices["high_limit"].lt(prices["low_limit"])
    basis_checks = _limit_basis_checks(panel) if limit_gate_mode == "causal_open" else None
    for column in REFERENCE_COLUMNS:
        series = panel[column] if column in panel else pd.Series(pd.NA, index=panel.index)
        present = series.notna()
        if column in status_fields:
            invalid = present & status[column].isna()
            required = pd.Series(True, index=panel.index)
        elif column == "limit_exempt_basis":
            invalid = present & (
                ~basis_checks.causal_eligible
                if basis_checks is not None
                else ~series.isin(LIMIT_EXEMPT_BY_BASIS)
            )
            required = pd.Series(limit_gate_mode == "causal_open", index=panel.index)
        else:
            numeric = prices[column]
            invalid = present & (~np.isfinite(numeric) | numeric.le(0.0))
            if column in {"high_limit", "low_limit"}:
                invalid |= present & inverted
            required = (
                limits_required if column in price_fields else pd.Series(False, index=panel.index)
            )
        unresolved = ~present | invalid
        audit[column] = {
            "source": field_sources.get(column),
            "non_null_rows": int(present.sum()),
            "coverage_ratio": float(present.mean()) if len(panel) else 1.0,
            "valid_rows": int((present & ~invalid).sum()),
            "missing_rows": int((~present).sum()),
            "invalid_rows": int(invalid.sum()),
            "required_rows": int(required.sum()),
            "fallback_rows": int((unresolved & required).sum()),
        }
    if basis_checks is not None:
        audit["limit_exempt_basis"].update(
            known_basis_rows=int(basis_checks.known_basis.sum()),
            pair_consistent_rows=int(basis_checks.pair_consistent.sum()),
            causal_eligible_rows=int(basis_checks.causal_eligible.sum()),
        )
    return audit


def normalize_reference_frame(reference_frame: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Normalize common source aliases and enforce unique daily keys."""
    if not isinstance(reference_frame, pd.DataFrame):
        raise TypeError("reference_frame must be a pandas DataFrame.")
    rename: dict[str, str] = {}
    if "trade_date" in reference_frame.columns and "datetime" not in reference_frame.columns:
        rename["trade_date"] = "datetime"
    if "wind_code" in reference_frame.columns and "instrument" not in reference_frame.columns:
        rename["wind_code"] = "instrument"
    if "raw_close" in reference_frame.columns and "close_raw" not in reference_frame.columns:
        rename["raw_close"] = "close_raw"
    if "raw_open" in reference_frame.columns and "open_raw" not in reference_frame.columns:
        rename["raw_open"] = "open_raw"
    normalized = reference_frame.rename(columns=rename).copy()
    required = {"datetime", "instrument"}
    missing = required.difference(normalized.columns)
    if missing:
        raise ValueError(f"Reference frame missing columns: {sorted(missing)}")
    normalized["datetime"] = pd.to_datetime(normalized["datetime"], errors="raise")
    normalized["instrument"] = normalized["instrument"].astype(str).str.strip()
    if normalized.duplicated(["datetime", "instrument"], keep=False).any():
        raise ValueError("Reference frame contains duplicate (datetime, instrument) rows.")
    normalized["__reference_row"] = True
    source = normalized.attrs.get("source") or normalized.attrs.get("provenance")
    return normalized.sort_values(["datetime", "instrument"]).reset_index(drop=True), source


def derive_reference_flags(
    panel: pd.DataFrame,
    *,
    mode: str,
    limit_gate_mode: str = "legacy_close",
    limit_tolerance: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Use valid reference values; retain legacy flags only for optional gaps."""
    work = panel.copy()
    status = {
        column: _reference_bool(work.get(column), index=work.index)
        for column in (*STATUS_ANCHOR_COLUMNS, "has_bar")
    }
    if mode == "required":
        if limit_gate_mode == "causal_open":
            unknown = pd.DataFrame(status, index=work.index).isna().any(axis=1)
            if unknown.any():
                _reject_causal_rows(
                    work,
                    pd.Series("", index=work.index).mask(unknown, "invalid_status"),
                    context="required status fields paused/has_bar/is_st/limit_exempt",
                )
        for column, values in status.items():
            if values.isna().any() or column not in work:
                raise ValueError(
                    f"reference required field {column!r} is unknown for "
                    f"{int(values.isna().sum())} rows; refusing to treat the row as tradable."
                )
    unknown_status = pd.DataFrame(status, index=work.index).isna().any(axis=1)

    def existing_flag(column: str) -> pd.Series:
        if column in work:
            return coerce_bool(work[column])
        return pd.Series(False, index=work.index, dtype=bool)

    paused = status["paused"]
    has_bar = status["has_bar"]
    exempt = status["limit_exempt"].fillna(False).astype(bool)
    # A known blocking status is sufficient to suspend. Clearing an old
    # suspension requires both affirmative status anchors in optional mode.
    suspended = (paused.eq(True) | has_bar.eq(False)).fillna(False).astype(bool)
    active = (paused.eq(False) & has_bar.eq(True)).fillna(False).astype(bool)
    work["is_suspended_flag"] = (
        existing_flag("is_suspended_flag").mask(active, False).mask(suspended, True)
    )
    work["is_st_flag"] = existing_flag("is_st_flag").where(
        status["is_st"].isna(), status["is_st"].fillna(False).astype(bool)
    )

    def numeric_price(column: str) -> pd.Series:
        if column not in work:
            return pd.Series(np.nan, index=work.index, dtype=float)
        return pd.to_numeric(work[column], errors="coerce").astype(float)

    gate_price_column = "open_raw" if limit_gate_mode == "causal_open" else "close_raw"
    gate_price = numeric_price(gate_price_column)
    high = numeric_price("high_limit")
    low = numeric_price("low_limit")
    valid_limits = (
        np.isfinite(gate_price)
        & gate_price.gt(0.0)
        & np.isfinite(high)
        & high.gt(0.0)
        & np.isfinite(low)
        & low.gt(0.0)
        & high.ge(low)
    )
    unknown_limits = ~suspended & ~exempt & ~valid_limits
    if mode == "required" and unknown_limits.any():
        if limit_gate_mode == "causal_open":
            _reject_causal_rows(
                work,
                pd.Series("", index=work.index).mask(unknown_limits, "invalid_limit_price"),
                context=f"high_limit/low_limit/{gate_price_column}",
            )
        raise ValueError(
            f"reference high_limit/low_limit/{gate_price_column} is unknown or invalid for "
            f"{int(unknown_limits.sum())} active rows; refusing to infer limit flags."
        )

    # An existing flag is never evidence that required reference prices exist.
    # Complete official prices replace stale Qlib flags in either direction.
    derive_limits = valid_limits & ~suspended & ~exempt
    clear_limits = suspended | exempt
    work["is_limit_up_flag"] = (
        existing_flag("is_limit_up_flag")
        .mask(derive_limits, gate_price.ge(high * (1.0 - limit_tolerance)))
        .mask(clear_limits, False)
    )
    work["is_limit_down_flag"] = (
        existing_flag("is_limit_down_flag")
        .mask(derive_limits, gate_price.le(low * (1.0 + limit_tolerance)))
        .mask(clear_limits, False)
    )
    work["is_limit_up_down_flag"] = work["is_limit_up_flag"] | work["is_limit_down_flag"]
    return work, {
        "unknown_status_rows": int(unknown_status.sum()),
        "unknown_limit_rows": int(unknown_limits.sum()),
        "fallback_rows": int((unknown_status | unknown_limits).sum()),
        "flag_fallback_rows": {
            "is_suspended_flag": int((~active & ~suspended).sum()),
            "is_st_flag": int(status["is_st"].isna().sum()),
            "is_limit_up_flag": int((~derive_limits & ~clear_limits).sum()),
            "is_limit_down_flag": int((~derive_limits & ~clear_limits).sum()),
        },
        "suspended_from_status_rows": int(suspended.sum()),
        "paused_rows": int(paused.eq(True).fillna(False).sum()),
        "no_bar_rows": int(has_bar.eq(False).fillna(False).sum()),
        "paused_and_no_bar_rows": int((paused.eq(True) & has_bar.eq(False)).fillna(False).sum()),
        "limit_up_rows": int(work["is_limit_up_flag"].sum()),
        "limit_down_rows": int(work["is_limit_down_flag"].sum()),
    }


def _reference_bool(series: pd.Series | None, *, index: pd.Index) -> pd.Series:
    """Parse only known boolean encodings; preserve invalid/missing values as NA."""
    if series is None:
        return pd.Series(pd.NA, index=index, dtype="boolean")

    def parse(value: Any) -> Any:
        if not pd.api.types.is_scalar(value):
            return pd.NA
        if pd.isna(value):
            return pd.NA
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, float, np.integer, np.floating)):
            return bool(value) if value in (0, 1) else pd.NA
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "t", "yes", "y"}:
                return True
            if normalized in {"0", "false", "f", "no", "n"}:
                return False
        return pd.NA

    return series.map(parse).astype("boolean")


__all__ = [
    "CausalReferenceValidationError",
    "REFERENCE_COLUMNS",
    "REFERENCE_MODES",
    "STATUS_ANCHOR_COLUMNS",
    "normalize_reference_frame",
    "prepare_reference_panel",
]
