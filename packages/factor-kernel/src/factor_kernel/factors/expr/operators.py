"""Static operator registry and support reporting for factor expressions."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace

from ..specs import (
    BatchOperatorSupportReport,
    ExpressionAnalysis,
    FactorSpec,
    FactorSupportReport,
    OperatorMissingSemantics,
    OperatorSpec,
    RecursiveMissingSemantics,
    RollingDropMissingSemantics,
    RollingMissingSemantics,
    compile_canonical_rewrite_templates,
)
from .expression_language import CANONICAL_LANGUAGE_ALIASES

_OPERATOR_PATTERN = re.compile(r"\b([A-Z][A-Z0-9_]*)\s*\(")
_FIELD_PATTERN = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*\b")

_ROLLING_DROP_EMIT = RollingDropMissingSemantics(
    clock="factual_rows",
    output="emit_reduction",
)
_ROLLING_DROP_REQUIRE_CURRENT = RollingDropMissingSemantics(
    clock="factual_rows",
    output="require_current",
)
_RECURSIVE_HOLD_MASK_ROLLING = RecursiveMissingSemantics(
    transition="hold",
    output="mask",
    eligibility="rolling_valid",
)
_RECURSIVE_DECAY_EMIT_CUMULATIVE = RecursiveMissingSemantics(
    transition="decay",
    output="emit_state",
    eligibility="cumulative_valid",
)


class OperatorRegistry:
    """Lookup table for expression operator support status."""

    def __init__(self, specs: Iterable[OperatorSpec]) -> None:
        self._specs = {spec.name.upper(): spec for spec in specs}

    def get(self, name: str) -> OperatorSpec | None:
        return self._specs.get(name.upper())

    def require(self, name: str) -> OperatorSpec:
        spec = self.get(name)
        if spec is None:
            raise KeyError(f"Unknown factor operator: {name!r}")
        return spec

    def is_runnable(self, name: str) -> bool:
        spec = self.get(name)
        return bool(spec and spec.is_runnable)

    def resolve_missing_semantics(self, name: str) -> OperatorMissingSemantics | None:
        """Resolve one direct declaration or explicit primitive alias."""
        current = self.require(name)
        visited: list[str] = []
        while current.missing_semantics_source is not None:
            normalized = current.name.upper()
            if normalized in visited:
                chain = " -> ".join([*visited, normalized])
                raise RuntimeError(f"Missing-semantics inheritance cycle: {chain}.")
            visited.append(normalized)
            current = self.require(current.missing_semantics_source)
        return current.missing_semantics

    def items(self) -> tuple[tuple[str, OperatorSpec], ...]:
        """Return deterministic entries without exposing mutable storage."""
        return tuple(sorted(self._specs.items()))

    def to_dict(self) -> dict[str, dict[str, object]]:
        return {name: spec.to_dict() for name, spec in sorted(self._specs.items())}


def audit_operator_missing_semantics(registry: OperatorRegistry) -> None:
    """Fail when runnable temporal primitives lack one auditable contract."""
    errors: list[str] = []
    for name, spec in registry.items():
        declaration = spec.missing_semantics
        source = spec.missing_semantics_source
        temporal = spec.window_semantics in {"rolling", "recursive"}

        if spec.lower_before_planning and (declaration is not None or source is not None):
            errors.append(f"{name}: lowered DAG must inherit semantics from its primitives")
            continue
        if (declaration is not None or source is not None) and not temporal:
            errors.append(
                f"{name}: {spec.window_semantics!r} operator cannot declare temporal missing semantics"
            )
            continue
        if (declaration is not None or source is not None) and not spec.is_runnable:
            errors.append(f"{name}: non-runnable operator cannot freeze missing semantics")
            continue

        owns_runtime_temporal_behavior = (
            temporal and spec.is_runnable and not spec.lower_before_planning
        )
        if owns_runtime_temporal_behavior and declaration is None and source is None:
            errors.append(f"{name}: runnable temporal primitive has no missing-semantics contract")
            continue

        if declaration is not None:
            if spec.window_semantics == "rolling" and not isinstance(
                declaration, RollingMissingSemantics
            ):
                errors.append(f"{name}: rolling operator declares non-rolling missing semantics")
            if spec.window_semantics == "recursive" and not isinstance(
                declaration, RecursiveMissingSemantics
            ):
                errors.append(
                    f"{name}: recursive operator declares non-recursive missing semantics"
                )

        if source is not None:
            try:
                inherited = registry.resolve_missing_semantics(name)
            except (KeyError, RuntimeError) as exc:
                errors.append(f"{name}: invalid missing-semantics source: {exc}")
                continue
            if inherited is None:
                errors.append(f"{name}: missing-semantics source {source!r} has no declaration")
            elif spec.window_semantics == "rolling" and not isinstance(
                inherited, RollingMissingSemantics
            ):
                errors.append(f"{name}: rolling alias inherits non-rolling missing semantics")
            elif spec.window_semantics == "recursive" and not isinstance(
                inherited, RecursiveMissingSemantics
            ):
                errors.append(f"{name}: recursive alias inherits non-recursive missing semantics")

    if errors:
        detail = "\n".join(f"- {error}" for error in errors)
        raise RuntimeError(f"Invalid operator missing-semantics registry:\n{detail}")


DEFAULT_OPERATOR_REGISTRY = OperatorRegistry(
    [
        OperatorSpec(
            "TS_MEAN", "qlib", "Mean", "binary", "native", missing_semantics=_ROLLING_DROP_EMIT
        ),
        OperatorSpec(
            "TS_STD", "qlib", "Std", "binary", "native", missing_semantics=_ROLLING_DROP_EMIT
        ),
        OperatorSpec(
            "TS_VAR", "qlib", "Var", "binary", "native", missing_semantics=_ROLLING_DROP_EMIT
        ),
        OperatorSpec(
            "TS_SUM", "qlib", "Sum", "binary", "native", missing_semantics=_ROLLING_DROP_EMIT
        ),
        OperatorSpec(
            "TS_MAX", "qlib", "Max", "binary", "native", missing_semantics=_ROLLING_DROP_EMIT
        ),
        OperatorSpec(
            "TS_MIN", "qlib", "Min", "binary", "native", missing_semantics=_ROLLING_DROP_EMIT
        ),
        OperatorSpec(
            "TS_QUANTILE",
            "qlib",
            "Quantile",
            "ternary",
            "native",
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_CORR",
            "qlib",
            "Corr",
            "ternary",
            "native",
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_COVARIANCE",
            "qlib",
            "Cov",
            "ternary",
            "native",
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_CORR_SEQUENCE",
            "pandas",
            None,
            "binary",
            "pandas_post",
            min_window=2,
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_COVARIANCE_SEQUENCE",
            "pandas",
            None,
            "binary",
            "pandas_post",
            min_window=2,
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_RANK",
            "qlib",
            "Rank",
            "binary",
            "native",
            missing_semantics=_ROLLING_DROP_REQUIRE_CURRENT,
        ),
        OperatorSpec(
            "TS_MAD", "qlib", "Mad", "binary", "native", missing_semantics=_ROLLING_DROP_EMIT
        ),
        OperatorSpec(
            "TS_MAD_MEDIAN",
            "pandas",
            None,
            "binary",
            "pandas_post",
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "WMA_EXP_DECAY",
            "pandas",
            None,
            "ternary",
            "pandas_post",
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "WMA_EXP_DECAY_0P9",
            "pandas",
            None,
            "binary",
            "pandas_post",
            missing_semantics_source="WMA_EXP_DECAY",
        ),
        OperatorSpec(
            "TS_ARGMAX",
            "pandas",
            None,
            "binary",
            "pandas_post",
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_ARGMIN",
            "pandas",
            None,
            "binary",
            "pandas_post",
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_ARGMAX_FROM_START",
            "pandas",
            None,
            "binary",
            "pandas_post",
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_ARGMIN_FROM_START",
            "pandas",
            None,
            "binary",
            "pandas_post",
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_KURT",
            "qlib",
            "Kurt",
            "binary",
            "native",
            min_window=4,
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_KURT_BIASED",
            "pandas",
            None,
            "binary",
            "pandas_post",
            min_window=4,
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_SKEW",
            "qlib",
            "Skew",
            "binary",
            "native",
            min_window=3,
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "TS_SKEW_BIASED",
            "pandas",
            None,
            "binary",
            "pandas_post",
            min_window=3,
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec("TS_PCTCHANGE", "rewrite", None, "binary", "native"),
        OperatorSpec("TS_PCTCHANGE_ZERO_FILL", "pandas", None, "binary", "pandas_post"),
        OperatorSpec(
            "MEAN", "qlib", "Mean", "binary", "native", missing_semantics_source="TS_MEAN"
        ),
        OperatorSpec("STD", "qlib", "Std", "binary", "native", missing_semantics_source="TS_STD"),
        OperatorSpec("VAR", "qlib", "Var", "binary", "native", missing_semantics_source="TS_VAR"),
        OperatorSpec("SUM", "qlib", "Sum", "binary", "native", missing_semantics_source="TS_SUM"),
        OperatorSpec(
            "COUNT",
            "rewrite",
            None,
            "binary",
            "native",
            canonical_lowering_expression="TS_SUM(IF($0, 1, 0), $1)",
        ),
        OperatorSpec("DELAY", "qlib", "Ref", "binary", "native"),
        OperatorSpec("DELTA", "qlib", "Delta", "binary", "native"),
        OperatorSpec("ABS", "qlib", "Abs", "unary", "native"),
        OperatorSpec("SIGN", "qlib", "Sign", "unary", "native"),
        OperatorSpec("POW", "qlib", "Power", "binary", "native"),
        OperatorSpec("LOG", "qlib", "Log", "unary", "native"),
        OperatorSpec("LOG1P", "rewrite", None, "unary", "native"),
        OperatorSpec("SQRT", "rewrite", None, "unary", "native"),
        OperatorSpec("EXP", "rewrite", None, "unary", "native"),
        OperatorSpec("MAX", "rewrite", None, "binary", "native"),
        OperatorSpec("MIN", "rewrite", None, "binary", "native"),
        OperatorSpec("RANK", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("ZSCORE", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("ZSCORE_SAMPLE", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("ZSCORE_POPULATION", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("CS_STD", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("CS_STD_SAMPLE", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("CS_STD_POPULATION", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("CS_QUANTILE", "pandas", None, "binary", "pandas_post"),
        OperatorSpec("KURT", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("KURT_BIASED", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("MEDIAN", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("SCALE", "pandas", None, "variable", "pandas_post"),
        OperatorSpec(
            "TS_ZSCORE",
            "rewrite",
            None,
            "binary",
            "native",
            missing_semantics=_ROLLING_DROP_REQUIRE_CURRENT,
        ),
        OperatorSpec(
            "TS_MEDIAN",
            "rewrite",
            None,
            "binary",
            "native",
            missing_semantics=_ROLLING_DROP_EMIT,
        ),
        OperatorSpec(
            "EMA",
            "qlib",
            "EMA",
            "binary",
            "native",
            missing_semantics=_RECURSIVE_DECAY_EMIT_CUMULATIVE,
        ),
        OperatorSpec(
            "WMA", "qlib", "WMA", "binary", "native", missing_semantics=_ROLLING_DROP_EMIT
        ),
        OperatorSpec(
            "SUMIF",
            "rewrite",
            None,
            "ternary",
            "native",
            canonical_lowering_expression="TS_SUM($0 * $2, $1)",
        ),
        OperatorSpec(
            "PERCENTILE",
            "rewrite",
            None,
            "ternary",
            "native",
            canonical_lowering_expression="TS_QUANTILE($0, $2, $1)",
        ),
        OperatorSpec("TS_QUANTILE_FULL_DOMAIN", "custom", None, "binary", "planned"),
        OperatorSpec("SEQUENCE", "custom", None, "unary", "planned"),
        OperatorSpec("SKEW", "pandas", None, "unary", "pandas_post"),
        OperatorSpec("SKEW_BIASED", "pandas", None, "unary", "pandas_post"),
        OperatorSpec(
            "REGRESI",
            "custom",
            None,
            "ternary",
            "native",
            min_window=2,
            missing_semantics=_ROLLING_DROP_REQUIRE_CURRENT,
        ),
        OperatorSpec(
            "SUMAC",
            "rewrite",
            None,
            "binary",
            "native",
            canonical_lowering_expression="TS_SUM($0, $1)",
        ),
    ]
)

_OPERATOR_PROMPT_METADATA: dict[str, tuple[str, str]] = {
    "ABS": ("elementwise", "Absolute value."),
    "ADV": ("time_series", "Rolling average daily value."),
    "BB_LOWER": ("time_series", "Lower Bollinger band at one rolling standard deviation."),
    "BB_MIDDLE": ("time_series", "Rolling mean used as the middle Bollinger band."),
    "BB_UPPER": ("time_series", "Upper Bollinger band at one rolling standard deviation."),
    "COUNT": ("time_series", "Rolling count of observations satisfying a condition."),
    "CS_SCALE": (
        "cross_sectional",
        "Scale each date so finite absolute values sum to the target (default 1).",
    ),
    "CUM_SUM": ("time_series", "Cumulative sum over time."),
    "DECAY_LINEAR": (
        "time_series",
        "Linear-decay rolling value with oldest-to-newest weights 1..n normalized by the full-window triangular sum.",
    ),
    "DECAYLINEAR": (
        "time_series",
        "Source spelling alias for DECAY_LINEAR with the same linear-decay weighting.",
    ),
    "DELAY": ("time_series", "Lagged reference value."),
    "DELTA": ("time_series", "Difference against a lagged value."),
    "EMA": ("time_series", "Exponential moving average."),
    "EXP": ("elementwise", "Exponential transform."),
    "FILTER": (
        "logical",
        "Multiply by a condition mask, setting finite values to zero where false.",
    ),
    "FLOOR": ("elementwise", "Round down to the nearest integer."),
    "HIGHDAY": ("time_series", "One-based periods since the oldest rolling maximum."),
    "HIGH_DAY": ("time_series", "One-based periods since the oldest rolling maximum."),
    "IF": ("logical", "Select between two series according to a condition."),
    "INDUSTRY_NEUTRALIZE": (
        "cross_sectional",
        "Subtract each date's industry-group mean: x minus the mean of finite x "
        "sharing the same category label on that date. A missing label or a "
        "non-finite x gives a missing value; a group of one gives 0.",
    ),
    "INV": ("elementwise", "Reciprocal of a value."),
    "KURT": ("cross_sectional", "Cross-sectional unbiased Fisher excess kurtosis."),
    "KURT_BIASED": (
        "cross_sectional",
        "Cross-sectional biased Fisher excess kurtosis used by AlphaLoop function_lib.",
    ),
    "LOG": ("elementwise", "Natural logarithm."),
    "LOG1P": ("elementwise", "Natural logarithm of one plus the input."),
    "LOWDAY": ("time_series", "One-based periods since the oldest rolling minimum."),
    "LOW_DAY": ("time_series", "One-based periods since the oldest rolling minimum."),
    "MACD": ("time_series", "Difference between short- and long-window exponential means."),
    "MAX": ("elementwise", "Elementwise maximum of two values."),
    "MEAN": ("time_series", "Rolling mean alias for TS_MEAN."),
    "MEDIAN": ("cross_sectional", "Cross-sectional median by date."),
    "MIN": ("elementwise", "Elementwise minimum of two values."),
    "PERCENTILE": (
        "time_series",
        "Rolling quantile with source-order arguments; equivalent to TS_QUANTILE(x, p, q).",
    ),
    "POW": ("elementwise", "Raise a series to a power."),
    "PROD": ("time_series", "Source spelling alias for TS_PRODUCT."),
    "PREVIOUS_OUTPUT": ("time_series", "Reference a previous generated output."),
    "RANK": ("cross_sectional", "Cross-sectional rank; distinct from TS_RANK."),
    "REGBETA": ("time_series", "Source alias for rolling regression beta with an intercept."),
    "REGRESI": ("time_series", "Current-point residual from rolling pair regression."),
    "REGRESSION_BETA": ("time_series", "Rolling pair-regression beta with an intercept."),
    "REGRESSION_BETA_SEQUENCE": (
        "time_series",
        "Rolling regression beta against fixed within-window observation ordinals.",
    ),
    "REGRESSION_RESIDUAL": ("time_series", "Rolling multivariate regression residual."),
    "REGRESSION_RESIDUAL_SEQUENCE": (
        "time_series",
        "Current-point rolling regression residual against observation ordinals.",
    ),
    "RETURNS": ("time_series", "One-period return."),
    "RMA": (
        "time_series",
        "Wilder moving average seeded by the first full-window arithmetic mean in run history, then alpha = 1/n.",
    ),
    "RSI": ("time_series", "Classic Wilder RSI with initial window means and alpha = 1/n."),
    "SCALE": (
        "cross_sectional",
        "Source spelling for cross-sectional absolute-sum scaling (default target 1).",
    ),
    "RSI_EMA_SPAN": (
        "time_series",
        "AlphaLoop-compatible RSI from adjusted span-based EMA gain/loss means (alpha = 2/(n+1)), retaining the recursive value across source gaps.",
    ),
    "SEQUENCE": ("time_series", "Broadcast a time-ordinal sequence."),
    "SIGN": ("elementwise", "Sign of a value."),
    "SIGNED_POWER": ("elementwise", "Signed power transform."),
    "SKEW": ("cross_sectional", "Cross-sectional sample skewness with bias correction."),
    "SKEW_BIASED": (
        "cross_sectional",
        "Cross-sectional biased moment skewness; date availability follows run policy.",
    ),
    "SMA": (
        "time_series",
        "Smoothed moving average recursion with alpha = m/n seeded by the first observed value (unadjusted, adjust=False).",
    ),
    "SMA_EWM_ADJUSTED": (
        "time_series",
        "AlphaLoop-compatible exponentially weighted mean with alpha = m/n using adjusted weights (adjust=True), cumulative min-periods, and pandas gap emission.",
    ),
    "SQRT": ("elementwise", "Square root."),
    "STD": ("time_series", "Rolling standard deviation alias for TS_STD."),
    "SUM": ("time_series", "Rolling sum alias for TS_SUM."),
    "SUMAC": ("time_series", "Rolling sum alias for TS_SUM."),
    "SUMIF": ("logical", "Rolling sum where a condition is true."),
    "TALIB": ("time_series", "Invoke a named TA-Lib function."),
    "TS_ARGMAX": ("time_series", "Zero-based periods since the oldest rolling maximum."),
    "TS_ARGMIN": ("time_series", "Zero-based periods since the oldest rolling minimum."),
    "TS_ARGMAX_FROM_START": (
        "time_series",
        "One-based position of the oldest rolling maximum, counted from the window start.",
    ),
    "TS_ARGMIN_FROM_START": (
        "time_series",
        "One-based position of the oldest rolling minimum, counted from the window start.",
    ),
    "TS_CORR": ("time_series", "Rolling correlation."),
    "TS_COVARIANCE": ("time_series", "Rolling covariance."),
    "TS_CORR_SEQUENCE": (
        "time_series",
        "Rolling correlation against per-instrument observation ordinals.",
    ),
    "TS_COVARIANCE_SEQUENCE": (
        "time_series",
        "Rolling covariance against per-instrument observation ordinals.",
    ),
    "TS_KURT": ("time_series", "Rolling unbiased Fisher excess kurtosis."),
    "TS_KURT_BIASED": (
        "time_series",
        "Rolling biased Fisher excess kurtosis; window availability follows run policy.",
    ),
    "TS_MAD": ("time_series", "Rolling mean absolute deviation."),
    "TS_MAD_MEDIAN": (
        "time_series",
        "Rolling median absolute deviation; missing windows follow run policy.",
    ),
    "WMA_EXP_DECAY": (
        "time_series",
        "Rolling exponentially decayed weighted mean with explicit decay.",
    ),
    "WMA_EXP_DECAY_0P9": (
        "time_series",
        "AlphaLoop-weight-compatible exponentially decayed mean (decay=0.9); "
        "missing windows follow run policy.",
    ),
    "TS_MAX": ("time_series", "Rolling maximum."),
    "TS_MEAN": ("time_series", "Rolling simple mean."),
    "TS_MEDIAN": ("time_series", "Rolling median."),
    "TS_MIN": ("time_series", "Rolling minimum."),
    "TS_PCTCHANGE": ("time_series", "Percentage change over a lag."),
    "TS_PCTCHANGE_ZERO_FILL": (
        "time_series",
        "AlphaLoop-compatible percentage change with zero-filled missing outputs.",
    ),
    "TS_PRODUCT": ("time_series", "Rolling product."),
    "TS_QUANTILE": ("time_series", "Rolling quantile."),
    "TS_QUANTILE_FULL_DOMAIN": (
        "time_series",
        "Non-causal full-input-domain quantile compatibility variant; execution is intentionally blocked.",
    ),
    "TS_RANK": ("time_series", "Rolling time-series rank."),
    "TS_RESI": ("time_series", "Rolling regression residual."),
    "TS_RSQUARE": ("time_series", "Rolling regression R-squared."),
    "TS_SKEW": ("time_series", "Rolling sample skewness with bias correction."),
    "TS_SKEW_BIASED": (
        "time_series",
        "Rolling biased Fisher-Pearson skewness; window availability follows run policy.",
    ),
    "TS_SLOPE": ("time_series", "Rolling regression slope."),
    "TS_STD": ("time_series", "Rolling standard deviation."),
    "TS_SUM": ("time_series", "Rolling sum."),
    "TS_VAR": ("time_series", "Rolling variance."),
    "TS_ZSCORE": ("time_series", "Rolling z-score."),
    "VAR": ("time_series", "Rolling variance alias for TS_VAR."),
    "WMA": ("time_series", "Weighted moving average."),
    "ZSCORE": ("cross_sectional", "Cross-sectional z-score."),
    "ZSCORE_SAMPLE": ("cross_sectional", "Cross-sectional z-score with sample standard deviation."),
    "ZSCORE_POPULATION": (
        "cross_sectional",
        "Cross-sectional z-score with population standard deviation.",
    ),
    "CS_STD": ("cross_sectional", "Cross-sectional sample standard deviation."),
    "CS_STD_SAMPLE": ("cross_sectional", "Cross-sectional sample standard deviation."),
    "CS_STD_POPULATION": (
        "cross_sectional",
        "Cross-sectional population standard deviation.",
    ),
    "CS_QUANTILE": (
        "cross_sectional",
        "Cross-sectional quantile by date using linear interpolation.",
    ),
}

# Canonical signatures used by static audit and translation. Keeping them beside the
# runtime registry prevents a second authority from forming in data modules.
_CANONICAL_SIGNATURES: dict[str, tuple[int, int, tuple[str, ...], str]] = {
    "ABS": (1, 1, ("series",), "qlib"),
    "ADV": (2, 2, ("series", "window"), "rewrite"),
    "BB_LOWER": (2, 2, ("series", "window"), "rewrite"),
    "BB_MIDDLE": (2, 2, ("series", "window"), "rewrite"),
    "BB_UPPER": (2, 2, ("series", "window"), "rewrite"),
    "COUNT": (2, 2, ("condition", "window"), "rewrite"),
    "CS_SCALE": (1, 2, ("series", "number"), "custom"),
    "CUM_SUM": (1, 1, ("series",), "custom"),
    "DECAY_LINEAR": (2, 2, ("series", "window"), "custom"),
    "DECAYLINEAR": (2, 2, ("series", "window"), "rewrite"),
    "DELAY": (2, 2, ("series", "positive_integer"), "qlib"),
    "EXP": (1, 1, ("series",), "rewrite"),
    "DELTA": (2, 2, ("series", "positive_integer"), "qlib"),
    "FILTER": (2, 2, ("series", "condition"), "rewrite"),
    "FLOOR": (1, 1, ("series",), "custom"),
    "HIGHDAY": (2, 2, ("series", "window"), "rewrite"),
    "HIGH_DAY": (2, 2, ("series", "window"), "rewrite"),
    "IF": (3, 3, ("condition", "series", "series"), "rewrite"),
    "INDUSTRY_NEUTRALIZE": (2, 2, ("series", "category_field"), "custom"),
    "INV": (1, 1, ("series",), "rewrite"),
    "KURT": (1, 1, ("series",), "custom"),
    "KURT_BIASED": (1, 1, ("series",), "custom"),
    "LOG": (1, 1, ("series",), "qlib"),
    "LOG1P": (1, 1, ("series",), "rewrite"),
    "LOWDAY": (2, 2, ("series", "window"), "rewrite"),
    "LOW_DAY": (2, 2, ("series", "window"), "rewrite"),
    "MACD": (3, 3, ("series", "window", "window"), "rewrite"),
    "MAX": (2, 2, ("series", "series"), "rewrite"),
    "MEDIAN": (1, 1, ("series",), "custom"),
    "MIN": (2, 2, ("series", "series"), "rewrite"),
    "PREVIOUS_OUTPUT": (1, 1, ("positive_integer",), "custom"),
    "PROD": (2, 2, ("series", "window"), "rewrite"),
    "REGRESSION_BETA": (3, 3, ("series", "series", "window"), "custom"),
    "REGRESSION_BETA_SEQUENCE": (
        3,
        3,
        ("series", "sequence_length", "window"),
        "custom",
    ),
    "REGRESSION_RESIDUAL": (5, 5, ("series", "series", "series", "series", "window"), "custom"),
    "REGRESSION_RESIDUAL_SEQUENCE": (
        3,
        3,
        ("series", "sequence_length", "window"),
        "custom",
    ),
    "RETURNS": (1, 1, ("series",), "rewrite"),
    "RMA": (2, 2, ("series", "window"), "custom"),
    "RSI": (2, 2, ("series", "window"), "rewrite"),
    "RSI_EMA_SPAN": (2, 2, ("series", "window"), "rewrite"),
    "SCALE": (1, 2, ("series", "number"), "custom"),
    "SEQUENCE": (1, 1, ("positive_integer",), "custom"),
    "SIGN": (1, 1, ("series",), "qlib"),
    "SIGNED_POWER": (2, 2, ("series", "series"), "rewrite"),
    "SMA": (3, 3, ("series", "window", "smoothing_numerator"), "custom"),
    "SMA_EWM_ADJUSTED": (3, 3, ("series", "window", "smoothing_numerator"), "custom"),
    "SUMIF": (3, 3, ("series", "window", "condition"), "rewrite"),
    "TALIB": (3, 64, ("function_name", "named_argument", "named_argument"), "talib"),
    "TS_ARGMAX": (2, 2, ("series", "window"), "custom"),
    "TS_ARGMIN": (2, 2, ("series", "window"), "custom"),
    "TS_ARGMAX_FROM_START": (2, 2, ("series", "window"), "custom"),
    "TS_ARGMIN_FROM_START": (2, 2, ("series", "window"), "custom"),
    "TS_CORR": (3, 3, ("series", "series", "window"), "qlib"),
    "TS_COVARIANCE": (3, 3, ("series", "series", "window"), "qlib"),
    "TS_CORR_SEQUENCE": (2, 2, ("series", "window"), "custom"),
    "TS_COVARIANCE_SEQUENCE": (2, 2, ("series", "window"), "custom"),
    "TS_KURT": (2, 2, ("series", "window"), "qlib"),
    "TS_KURT_BIASED": (2, 2, ("series", "window"), "custom"),
    "TS_MAX": (2, 2, ("series", "window"), "qlib"),
    "TS_MEAN": (2, 2, ("series", "window"), "qlib"),
    "TS_MEDIAN": (2, 2, ("series", "window"), "rewrite"),
    "TS_MIN": (2, 2, ("series", "window"), "qlib"),
    "TS_PCTCHANGE": (2, 2, ("series", "positive_integer"), "rewrite"),
    "TS_PCTCHANGE_ZERO_FILL": (2, 2, ("series", "positive_integer"), "custom"),
    "TS_PRODUCT": (2, 2, ("series", "window"), "custom"),
    "TS_QUANTILE": (3, 3, ("series", "window", "quantile"), "qlib"),
    "TS_RANK": (2, 2, ("series", "window"), "qlib"),
    "TS_RESI": (2, 2, ("series", "window"), "qlib"),
    "TS_RSQUARE": (2, 2, ("series", "window"), "qlib"),
    "TS_SLOPE": (2, 2, ("series", "window"), "qlib"),
    "TS_STD": (2, 2, ("series", "window"), "qlib"),
    "TS_SUM": (2, 2, ("series", "window"), "qlib"),
    "TS_ZSCORE": (2, 2, ("series", "window"), "rewrite"),
    "WMA": (2, 2, ("series", "window"), "qlib"),
    "EMA": (2, 2, ("series", "window"), "qlib"),
    "MEAN": (2, 2, ("series", "window"), "qlib"),
    "PERCENTILE": (3, 3, ("series", "quantile", "window"), "rewrite"),
    "POW": (2, 2, ("series", "number"), "qlib"),
    "RANK": (1, 1, ("series",), "custom"),
    "REGBETA": (3, 3, ("series", "series", "window"), "rewrite"),
    "REGRESI": (3, 3, ("series", "series", "window"), "custom"),
    "SKEW": (1, 1, ("series",), "custom"),
    "SKEW_BIASED": (1, 1, ("series",), "custom"),
    "SQRT": (1, 1, ("series",), "rewrite"),
    "STD": (2, 2, ("series", "window"), "qlib"),
    "SUM": (2, 2, ("series", "window"), "qlib"),
    "SUMAC": (2, 2, ("series", "window"), "rewrite"),
    "TS_MAD": (2, 2, ("series", "window"), "qlib"),
    "TS_MAD_MEDIAN": (2, 2, ("series", "window"), "custom"),
    "WMA_EXP_DECAY": (3, 3, ("series", "window", "decay"), "custom"),
    "WMA_EXP_DECAY_0P9": (2, 2, ("series", "window"), "custom"),
    "TS_SKEW": (2, 2, ("series", "window"), "qlib"),
    "TS_SKEW_BIASED": (2, 2, ("series", "window"), "custom"),
    "TS_VAR": (2, 2, ("series", "window"), "qlib"),
    "VAR": (2, 2, ("series", "window"), "qlib"),
    "ZSCORE": (1, 1, ("series",), "custom"),
    "ZSCORE_SAMPLE": (1, 1, ("series",), "custom"),
    "ZSCORE_POPULATION": (1, 1, ("series",), "custom"),
    "CS_STD": (1, 1, ("series",), "custom"),
    "CS_STD_SAMPLE": (1, 1, ("series",), "custom"),
    "CS_STD_POPULATION": (1, 1, ("series",), "custom"),
    "CS_QUANTILE": (2, 2, ("series", "quantile"), "custom"),
    "TS_QUANTILE_FULL_DOMAIN": (2, 2, ("series", "quantile"), "custom"),
}

_ADDITIONAL_OPERATOR_SPECS = (
    OperatorSpec(
        "ADV",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="TS_MEAN($0, $1)",
    ),
    OperatorSpec(
        "BB_LOWER",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="TS_MEAN($0, $1) - TS_STD($0, $1)",
    ),
    OperatorSpec(
        "BB_MIDDLE",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="TS_MEAN($0, $1)",
    ),
    OperatorSpec(
        "BB_UPPER",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="TS_MEAN($0, $1) + TS_STD($0, $1)",
    ),
    OperatorSpec("CS_SCALE", "pandas", None, "variable", "pandas_post"),
    OperatorSpec("CUM_SUM", "custom", None, "unary", "planned"),
    OperatorSpec(
        "DECAY_LINEAR",
        "custom",
        None,
        "binary",
        "native",
        missing_semantics=_ROLLING_DROP_EMIT,
    ),
    OperatorSpec(
        "DECAYLINEAR",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="DECAY_LINEAR($0, $1)",
    ),
    OperatorSpec(
        "FILTER",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="$0 * $1",
    ),
    OperatorSpec("FLOOR", "pandas", None, "unary", "pandas_post"),
    OperatorSpec(
        "HIGHDAY",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="TS_ARGMAX($0, $1) + 1",
    ),
    OperatorSpec(
        "HIGH_DAY",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="TS_ARGMAX($0, $1) + 1",
    ),
    OperatorSpec(
        "IF",
        "rewrite",
        None,
        "ternary",
        "native",
        canonical_lowering_expression="IF($0, $1, $2)",
    ),
    OperatorSpec("INDUSTRY_NEUTRALIZE", "custom", None, "binary", "native"),
    OperatorSpec(
        "INV",
        "rewrite",
        None,
        "unary",
        "native",
        canonical_lowering_expression="1 / $0",
    ),
    OperatorSpec(
        "LOWDAY",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="TS_ARGMIN($0, $1) + 1",
    ),
    OperatorSpec(
        "LOW_DAY",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="TS_ARGMIN($0, $1) + 1",
    ),
    OperatorSpec(
        "MACD",
        "rewrite",
        None,
        "ternary",
        "native",
        canonical_lowering_expression="EMA($0, $1) - EMA($0, $2)",
    ),
    OperatorSpec("PREVIOUS_OUTPUT", "custom", None, "unary", "planned"),
    OperatorSpec(
        "PROD",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="TS_PRODUCT($0, $1)",
    ),
    OperatorSpec(
        "REGBETA",
        "rewrite",
        None,
        "ternary",
        "native",
        canonical_lowering_expression="REGRESSION_BETA($0, $1, $2)",
    ),
    OperatorSpec(
        "REGRESSION_BETA",
        "custom",
        None,
        "ternary",
        "native",
        min_window=2,
        missing_semantics=_ROLLING_DROP_EMIT,
    ),
    OperatorSpec(
        "REGRESSION_BETA_SEQUENCE",
        "custom",
        None,
        "ternary",
        "native",
        min_window=2,
        missing_semantics=_ROLLING_DROP_EMIT,
    ),
    OperatorSpec("REGRESSION_RESIDUAL", "custom", None, "variable", "planned"),
    OperatorSpec(
        "REGRESSION_RESIDUAL_SEQUENCE",
        "custom",
        None,
        "ternary",
        "native",
        min_window=2,
        missing_semantics=_ROLLING_DROP_REQUIRE_CURRENT,
    ),
    OperatorSpec(
        "RETURNS",
        "rewrite",
        None,
        "unary",
        "native",
        canonical_lowering_expression="($0 / DELAY($0, 1)) - 1",
    ),
    OperatorSpec(
        "RMA",
        "custom",
        None,
        "binary",
        "native",
        min_window=2,
        missing_semantics=_RECURSIVE_HOLD_MASK_ROLLING,
    ),
    OperatorSpec(
        "RSI",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression=(
            "IF((RMA(MAX(DELTA($0, 1), 0), $1) + "
            "RMA(MAX(0 - DELTA($0, 1), 0), $1)) == 0, 0, "
            "(100 * RMA(MAX(DELTA($0, 1), 0), $1)) / "
            "(RMA(MAX(DELTA($0, 1), 0), $1) + "
            "RMA(MAX(0 - DELTA($0, 1), 0), $1)))"
        ),
        min_window=2,
    ),
    OperatorSpec(
        "RSI_EMA_SPAN",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression=(
            "(100 * EMA(MAX(DELTA($0, 1), 0), $1)) / "
            "(EMA(MAX(DELTA($0, 1), 0), $1) + "
            "EMA(MAX(0 - DELTA($0, 1), 0), $1))"
        ),
    ),
    OperatorSpec(
        "SIGNED_POWER",
        "rewrite",
        None,
        "binary",
        "native",
        canonical_lowering_expression="SIGN($0) * POW(ABS($0), $1)",
    ),
    OperatorSpec(
        "SMA",
        "custom",
        None,
        "ternary",
        "native",
        min_window=2,
        missing_semantics=_RECURSIVE_HOLD_MASK_ROLLING,
    ),
    OperatorSpec(
        "SMA_EWM_ADJUSTED",
        "pandas",
        None,
        "ternary",
        "pandas_post",
        min_window=2,
        missing_semantics=_RECURSIVE_DECAY_EMIT_CUMULATIVE,
    ),
    OperatorSpec("TALIB", "talib", None, "variable", "planned"),
    OperatorSpec(
        "TS_PRODUCT",
        "custom",
        None,
        "binary",
        "native",
        missing_semantics=_ROLLING_DROP_EMIT,
    ),
    OperatorSpec(
        "TS_RESI",
        "qlib",
        "Resi",
        "binary",
        "native",
        min_window=2,
        missing_semantics=_ROLLING_DROP_REQUIRE_CURRENT,
    ),
    OperatorSpec(
        "TS_RSQUARE",
        "qlib",
        "Rsquare",
        "binary",
        "native",
        min_window=2,
        missing_semantics=_ROLLING_DROP_EMIT,
    ),
    OperatorSpec(
        "TS_SLOPE",
        "qlib",
        "Slope",
        "binary",
        "native",
        min_window=2,
        missing_semantics=_ROLLING_DROP_EMIT,
    ),
)


# Runtime policy semantics belong to the operator contract, rather than to an
# evaluator/planner name allow-list.  ``rolling`` and ``recursive`` depend on
# a window/min-periods contract; ``lag`` intentionally does not.  Every
# registered canonical operator must be classified here before the final
# immutable OperatorSpec registry is constructed.
_WINDOW_SEMANTICS: dict[str, str] = {
    "ABS": "none",
    "ADV": "rolling",
    "BB_LOWER": "rolling",
    "BB_MIDDLE": "rolling",
    "BB_UPPER": "rolling",
    "COUNT": "rolling",
    "CS_SCALE": "none",
    "CUM_SUM": "cumulative",
    "DECAY_LINEAR": "rolling",
    "DECAYLINEAR": "rolling",
    "DELAY": "lag",
    "DELTA": "lag",
    "EMA": "recursive",
    "EXP": "none",
    "FILTER": "none",
    "FLOOR": "none",
    "HIGHDAY": "rolling",
    "HIGH_DAY": "rolling",
    "IF": "none",
    "INDUSTRY_NEUTRALIZE": "none",
    "INV": "none",
    "KURT": "none",
    "KURT_BIASED": "none",
    "LOG": "none",
    "LOG1P": "none",
    "LOWDAY": "rolling",
    "LOW_DAY": "rolling",
    "MACD": "recursive",
    "MAX": "none",
    "MEAN": "rolling",
    "MEDIAN": "none",
    "MIN": "none",
    "PERCENTILE": "rolling",
    "POW": "none",
    "PREVIOUS_OUTPUT": "lag",
    "PROD": "rolling",
    "RANK": "none",
    "REGBETA": "rolling",
    "REGRESI": "rolling",
    "REGRESSION_BETA": "rolling",
    "REGRESSION_BETA_SEQUENCE": "rolling",
    "REGRESSION_RESIDUAL": "rolling",
    "REGRESSION_RESIDUAL_SEQUENCE": "rolling",
    "RMA": "recursive",
    "RSI": "recursive",
    "RSI_EMA_SPAN": "recursive",
    "SCALE": "none",
    "RETURNS": "lag",
    "SEQUENCE": "none",
    "SIGN": "none",
    "SIGNED_POWER": "none",
    "SKEW": "none",
    "SKEW_BIASED": "none",
    "SMA": "recursive",
    "SMA_EWM_ADJUSTED": "recursive",
    "SQRT": "none",
    "STD": "rolling",
    "SUM": "rolling",
    "SUMAC": "rolling",
    "SUMIF": "rolling",
    "TALIB": "external",
    "TS_ARGMAX": "rolling",
    "TS_ARGMIN": "rolling",
    "TS_ARGMAX_FROM_START": "rolling",
    "TS_ARGMIN_FROM_START": "rolling",
    "TS_CORR": "rolling",
    "TS_COVARIANCE": "rolling",
    "TS_CORR_SEQUENCE": "rolling",
    "TS_COVARIANCE_SEQUENCE": "rolling",
    "TS_KURT": "rolling",
    "TS_KURT_BIASED": "rolling",
    "TS_MAD": "rolling",
    "TS_MAD_MEDIAN": "rolling",
    "WMA_EXP_DECAY": "rolling",
    "WMA_EXP_DECAY_0P9": "rolling",
    "TS_MAX": "rolling",
    "TS_MEAN": "rolling",
    "TS_MEDIAN": "rolling",
    "TS_MIN": "rolling",
    "TS_PCTCHANGE": "lag",
    "TS_PCTCHANGE_ZERO_FILL": "lag",
    "TS_PRODUCT": "rolling",
    "TS_QUANTILE": "rolling",
    "TS_QUANTILE_FULL_DOMAIN": "full_domain",
    "TS_RANK": "rolling",
    "TS_RESI": "rolling",
    "TS_RSQUARE": "rolling",
    "TS_SKEW": "rolling",
    "TS_SKEW_BIASED": "rolling",
    "TS_SLOPE": "rolling",
    "TS_STD": "rolling",
    "TS_SUM": "rolling",
    "TS_VAR": "rolling",
    "TS_ZSCORE": "rolling",
    "VAR": "rolling",
    "WMA": "rolling",
    "ZSCORE": "none",
    "ZSCORE_SAMPLE": "none",
    "ZSCORE_POPULATION": "none",
    "CS_STD": "none",
    "CS_STD_SAMPLE": "none",
    "CS_STD_POPULATION": "none",
    "CS_QUANTILE": "none",
}


def _with_signature(spec: OperatorSpec) -> OperatorSpec:
    signature = _CANONICAL_SIGNATURES.get(spec.name)
    if signature is None:
        raise ValueError(f"Missing canonical signature for operator {spec.name!r}.")
    metadata = _OPERATOR_PROMPT_METADATA.get(spec.name)
    if metadata is None:
        raise ValueError(f"Missing prompt metadata for operator {spec.name!r}.")
    window_semantics = _WINDOW_SEMANTICS.get(spec.name)
    if window_semantics is None:
        raise ValueError(f"Missing window semantics for operator {spec.name!r}.")
    minimum, maximum, kinds, execution = signature
    if spec.min_window is not None:
        if spec.min_window <= 0:
            raise ValueError(f"Operator {spec.name!r} min_window must be positive.")
        if "window" not in kinds:
            raise ValueError(
                f"Operator {spec.name!r} declares min_window without a window argument."
            )
    scope, description = metadata
    return replace(
        spec,
        min_args=minimum,
        max_args=maximum,
        argument_kinds=kinds,
        static_execution=execution,
        scope=scope,
        description=description,
        window_semantics=window_semantics,
    )


DEFAULT_OPERATOR_REGISTRY = OperatorRegistry(
    compile_canonical_rewrite_templates(
        [_with_signature(spec) for _, spec in DEFAULT_OPERATOR_REGISTRY.items()]
        + [_with_signature(spec) for spec in _ADDITIONAL_OPERATOR_SPECS]
    )
)
audit_operator_missing_semantics(DEFAULT_OPERATOR_REGISTRY)


def analyze_operator_usage(
    expression: str,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    expression_language: str = "canonical",
) -> ExpressionAnalysis:
    """Return static registry coverage for one expression language.

    Qlib-native source is a trusted parser boundary.  Its function names are
    retained for provenance but must not be incorrectly classified against the
    canonical operator registry.
    """
    expr = str(expression).strip()
    language = str(expression_language).strip().lower()
    if language in CANONICAL_LANGUAGE_ALIASES:
        # Imported lazily because the normalizer resolves names through this registry.
        from .normalizer import normalize_canonical_expression

        expr = normalize_canonical_expression(expr, registry=registry)

    fields = sorted(set(_FIELD_PATTERN.findall(expr)))
    operators = sorted(set(match.upper() for match in _OPERATOR_PATTERN.findall(expr)))

    if language == "qlib":
        return ExpressionAnalysis(
            expression=expr,
            fields=fields,
            operators=operators,
            unsupported_operators=[],
            planned_operators=[],
            unknown_operators=[],
            support_status="supported",
        )
    if language not in CANONICAL_LANGUAGE_ALIASES:
        return ExpressionAnalysis(
            expression=expr,
            fields=fields,
            operators=operators,
            unsupported_operators=[],
            planned_operators=[],
            unknown_operators=[],
            support_status="source_language_requires_translation",
        )

    unsupported: list[str] = []
    planned: list[str] = []
    unknown: list[str] = []
    for op in operators:
        spec = registry.get(op)
        if spec is None:
            unknown.append(op)
        elif spec.support_level == "planned":
            planned.append(op)
        elif not spec.is_runnable:
            unsupported.append(op)

    if unknown:
        support_status = "unknown_operator"
    elif unsupported:
        support_status = "unsupported_operator"
    elif planned:
        support_status = "planned_operator"
    else:
        support_status = "supported"

    return ExpressionAnalysis(
        expression=expr,
        fields=fields,
        operators=operators,
        unsupported_operators=unsupported,
        planned_operators=planned,
        unknown_operators=unknown,
        support_status=support_status,
    )


def analyze_factor_support(
    spec: FactorSpec,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> FactorSupportReport:
    metadata = spec.metadata if isinstance(spec.metadata, dict) else {}
    expression_language = str(
        metadata.get("expression_language") or metadata.get("expression_lang") or "canonical"
    )
    analysis = analyze_operator_usage(
        spec.expression,
        registry=registry,
        expression_language=expression_language,
    )
    return FactorSupportReport(
        factor_id=spec.factor_id,
        factor_name=spec.factor_name,
        expression=spec.expression,
        analysis=analysis,
    )


def analyze_factor_support_batch(
    specs: list[FactorSpec],
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
) -> BatchOperatorSupportReport:
    by_factor = [analyze_factor_support(spec, registry=registry) for spec in specs]
    operator_counts: Counter[str] = Counter()
    unsupported_counts: Counter[str] = Counter()
    for item in by_factor:
        operator_counts.update(item.analysis.operators)
        unsupported_counts.update(item.analysis.unknown_operators)
        unsupported_counts.update(item.analysis.unsupported_operators)
        unsupported_counts.update(item.analysis.planned_operators)

    supported = sum(1 for item in by_factor if item.support_status == "supported")
    return BatchOperatorSupportReport(
        total_factors=len(by_factor),
        supported_factors=supported,
        unsupported_factors=len(by_factor) - supported,
        operator_counts=dict(sorted(operator_counts.items())),
        unsupported_operator_counts=dict(sorted(unsupported_counts.items())),
        by_factor=by_factor,
    )


__all__ = [
    "DEFAULT_OPERATOR_REGISTRY",
    "OperatorRegistry",
    "analyze_factor_support",
    "analyze_factor_support_batch",
    "analyze_operator_usage",
]
