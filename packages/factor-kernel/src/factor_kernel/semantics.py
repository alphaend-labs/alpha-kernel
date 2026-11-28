"""Versioned run-level semantics for factor evaluation.

An evaluation policy is deliberately owned by a run, not selected ad hoc by
individual operators. Operators with genuinely different mathematics must use
explicit canonical variants instead of silently overriding this contract.
"""

from __future__ import annotations

from dataclasses import dataclass

from factor_kernel.formula_language import CANONICAL_FORMULA_LANGUAGE


@dataclass(frozen=True)
class FactorEvaluationPolicy:
    """NaN and rolling-window contract shared by every expression in one run."""

    policy_id: str = "canonical_daily_v1"
    semantic_version: str = "1.0.0"
    rolling_min_periods: str = "one"
    rolling_missing: str = "skip_available"
    input_missing: str = "propagate"
    arithmetic_missing: str = "propagate"
    division_by_zero: str = "nan"
    non_finite_output: str = "coerce_to_nan"
    cross_sectional_missing: str = "exclude_then_restore_nan"
    condition_missing: str = "two_valued_false"
    panel_alignment: str = "outer_union"
    final_missing: str = "preserve_nan"

    def __post_init__(self) -> None:
        allowed = {
            "rolling_min_periods": {"one", "window"},
            "rolling_missing": {"skip_available"},
            "input_missing": {"propagate"},
            "arithmetic_missing": {"propagate"},
            "division_by_zero": {"nan"},
            "condition_missing": {"two_valued_false", "propagate"},
            "panel_alignment": {"outer_union", "inner_intersection"},
            "non_finite_output": {"coerce_to_nan", "preserve"},
            "cross_sectional_missing": {"exclude_then_restore_nan"},
            "final_missing": {"preserve_nan"},
        }
        for field_name, choices in allowed.items():
            value = getattr(self, field_name)
            if value not in choices:
                raise ValueError(f"{field_name} must be one of {sorted(choices)!r}, got {value!r}.")

    def min_periods_for(self, window: int) -> int:
        """Resolve the policy's symbolic rolling threshold for one window."""
        if window <= 0:
            raise ValueError(f"window must be positive, got {window!r}.")
        if self.rolling_min_periods == "one":
            return 1
        if self.rolling_min_periods == "window":
            return window
        raise ValueError(
            f"rolling_min_periods must be 'one' or 'window', got {self.rolling_min_periods!r}."
        )

    @property
    def qlib_expression_compatible(self) -> bool:
        """Whether an entire expression may be sent to Qlib without materialization."""
        return not self.requires_local_materialization

    @property
    def requires_local_materialization(self) -> bool:
        """Whether policy-sensitive expression nodes need a local materializer."""
        return (
            self.rolling_min_periods != "one"
            or self.rolling_missing != "skip_available"
            or self.condition_missing != "two_valued_false"
            or self.panel_alignment != "outer_union"
        )

    @property
    def requires_local_panel_alignment(self) -> bool:
        """Whether multi-input nodes must be materialized before evaluation."""
        return self.panel_alignment != "outer_union"

    @property
    def requires_local_rolling_materialization(self) -> bool:
        """Whether rolling nodes must not rely on Qlib's native defaults."""
        return self.rolling_min_periods != "one" or self.rolling_missing != "skip_available"

    def to_dict(self) -> dict[str, str]:
        return {
            "policy_id": self.policy_id,
            "semantic_version": self.semantic_version,
            "rolling_min_periods": self.rolling_min_periods,
            "rolling_missing": self.rolling_missing,
            "input_missing": self.input_missing,
            "arithmetic_missing": self.arithmetic_missing,
            "division_by_zero": self.division_by_zero,
            "non_finite_output": self.non_finite_output,
            "cross_sectional_missing": self.cross_sectional_missing,
            "condition_missing": self.condition_missing,
            "panel_alignment": self.panel_alignment,
            "final_missing": self.final_missing,
        }

    def to_formula_policy_dict(self) -> dict[str, object]:
        """Compatibility projection used by ``alphaend_formula/v1`` data."""
        if self.rolling_min_periods != "one":
            raise ValueError(
                f"{CANONICAL_FORMULA_LANGUAGE} can represent only rolling_min_periods='one'; "
                f"cannot project {self.policy_id!r} with {self.rolling_min_periods!r}."
            )
        return {
            "input_missing": self.input_missing,
            "arithmetic_missing": self.arithmetic_missing,
            "division_by_zero": self.division_by_zero,
            "non_finite_output": self.non_finite_output,
            "rolling_min_periods": 1,
            "cross_sectional_missing": self.cross_sectional_missing,
            "condition_missing": self.condition_missing,
            "panel_alignment": self.panel_alignment,
            "final_missing": self.final_missing,
        }


CANONICAL_DAILY_V1 = FactorEvaluationPolicy()
"""Current Qlib-compatible default for daily factor evaluation."""

STRICT_WINDOW_DAILY_V1 = FactorEvaluationPolicy(
    policy_id="strict_window_daily_v1",
    rolling_min_periods="window",
)
"""Candidate profile; Qlib direct evaluation intentionally rejects it for now."""


__all__ = [
    "CANONICAL_DAILY_V1",
    "STRICT_WINDOW_DAILY_V1",
    "FactorEvaluationPolicy",
]
