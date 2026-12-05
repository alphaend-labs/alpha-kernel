"""Declared frame-materializer capabilities for canonical expression execution.

The execution planner cannot import the evaluator, but both must agree on the
same question: which AST node can cross from Qlib leaves into a keyed value
frame, and which evaluator handler owns that node.  This module is the shared
contract.  The evaluator supplies the handler implementations; tests guard
that every declared handler key is actually registered there.

Window semantics deliberately do *not* live here.  They belong to
``OperatorSpec.window_semantics`` because they are operator meaning, whereas
this table only describes available local execution implementations.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..specs import (
    OperatorMissingSemantics,
    RecursiveMissingSemantics,
    RollingDropMissingSemantics,
)


@dataclass(frozen=True)
class FrameMaterializerCapability:
    """One resolved-AST shape that the frame evaluator can materialize.

    An empty ``operators`` tuple means every operator for ``node_kind`` uses
    the handler.  Call capabilities must name their canonical operators
    explicitly, so adding a public local call has one auditable registration
    point rather than a planner/evaluator allow-list pair.
    """

    node_kind: str
    handler_key: str
    operator_aliases: tuple[tuple[str, str], ...] = ()
    min_args: int | None = None
    max_args: int | None = None
    panel_handler_key: str | None = None
    scalar_handler_key: str | None = None

    @property
    def operators(self) -> tuple[str, ...]:
        """Canonical operators owned by this capability."""
        return tuple(operator for operator, _ in self.operator_aliases)

    def handler_operator_for(self, operator: str) -> str:
        """Return this handler's implementation name for a canonical operator."""
        for canonical, implementation in self.operator_aliases:
            if canonical == operator:
                return implementation
        raise KeyError(
            f"{operator!r} is not declared by frame materializer handler {self.handler_key!r}."
        )

    def matches(
        self,
        node_kind: str,
        operator: str | None = None,
        num_children: int | None = None,
    ) -> bool:
        """Return whether this capability owns the given normalized AST node."""
        return (
            self.node_kind == node_kind
            and (not self.operator_aliases or operator in self.operators)
            and (self.min_args is None or num_children is None or self.min_args <= num_children)
            and (self.max_args is None or num_children is None or num_children <= self.max_args)
        )


@dataclass(frozen=True)
class NumericBackendCapability:
    """One numeric implementation available for a resolved local AST node.

    ``runtime_route`` remains responsible for choosing a Qlib boundary versus
    local AST materialization.  This table answers the orthogonal question:
    once a node is local, which numeric implementation is approved to execute
    it.  It deliberately lives beside the frame capability contract, not in a
    concrete evaluator, so future torch support extends the same truth
    source.
    """

    backend: str
    node_kind: str
    handler_key: str
    operators: tuple[str, ...] = ()
    min_args: int | None = None
    max_args: int | None = None
    value_contract: str = "panel"

    def __post_init__(self) -> None:
        if self.value_contract != "panel":
            raise ValueError(
                f"Unsupported numeric capability value contract: {self.value_contract!r}."
            )

    def matches(
        self,
        backend: str,
        node_kind: str,
        operator: str | None = None,
        num_children: int | None = None,
    ) -> bool:
        return (
            self.backend == backend
            and self.node_kind == node_kind
            and (not self.operators or operator in self.operators)
            and (self.min_args is None or num_children is None or self.min_args <= num_children)
            and (self.max_args is None or num_children is None or num_children <= self.max_args)
        )


@dataclass(frozen=True)
class QlibDelegatedMissingSemanticsCapability:
    """Missing semantics verified for one or more Qlib expression operators."""

    qlib_operators: tuple[str, ...]
    missing_semantics: OperatorMissingSemantics

    def matches(self, qlib_operator: str) -> bool:
        return qlib_operator in self.qlib_operators


QLIB_DELEGATED_MISSING_SEMANTICS_CAPABILITIES: tuple[
    QlibDelegatedMissingSemanticsCapability, ...
] = (
    QlibDelegatedMissingSemanticsCapability(
        (
            "Corr",
            "Cov",
            "Kurt",
            "Mad",
            "Max",
            "Mean",
            "Min",
            "Quantile",
            "Skew",
            "Std",
            "Sum",
            "Var",
            "WMA",
            "Slope",
            "Rsquare",
        ),
        RollingDropMissingSemantics(clock="factual_rows", output="emit_reduction"),
    ),
    QlibDelegatedMissingSemanticsCapability(
        ("Rank",),
        RollingDropMissingSemantics(clock="factual_rows", output="require_current"),
    ),
    QlibDelegatedMissingSemanticsCapability(
        ("Resi",),
        RollingDropMissingSemantics(clock="factual_rows", output="require_current"),
    ),
    QlibDelegatedMissingSemanticsCapability(
        ("EMA",),
        RecursiveMissingSemantics(
            transition="decay",
            output="emit_state",
            eligibility="cumulative_valid",
        ),
    ),
)


# Generic AST materialization is independent of a named factor operator.
# ``unary`` is split so an unsupported future unary token cannot inherit a
# numeric handler merely from sharing the node kind.
FRAME_MATERIALIZER_CAPABILITIES: tuple[FrameMaterializerCapability, ...] = (
    FrameMaterializerCapability("group", "group", panel_handler_key="group"),
    FrameMaterializerCapability(
        "binary",
        "binary",
        (("+", "+"), ("-", "-"), ("*", "*"), ("/", "/")),
        panel_handler_key="binary",
        scalar_handler_key="binary",
    ),
    FrameMaterializerCapability(
        "comparison",
        "comparison",
        tuple((operator, operator) for operator in (">", "<", ">=", "<=", "==", "!=")),
        panel_handler_key="comparison",
    ),
    FrameMaterializerCapability(
        "logical",
        "logical",
        (("&&", "&&"), ("||", "||")),
        panel_handler_key="logical",
    ),
    FrameMaterializerCapability("ternary", "ternary", (("IF", "IF"),), panel_handler_key="ternary"),
    FrameMaterializerCapability(
        "unary",
        "unary_numeric",
        (("+", "+"), ("-", "-")),
        panel_handler_key="unary",
        scalar_handler_key="unary",
    ),
    FrameMaterializerCapability(
        "unary", "unary_condition", (("!", "!"),), panel_handler_key="unary"
    ),
    FrameMaterializerCapability(
        "call",
        "cross_sectional",
        (
            ("RANK", "RANK"),
            ("ZSCORE", "ZSCORE_SAMPLE"),
            ("ZSCORE_SAMPLE", "ZSCORE_SAMPLE"),
            ("ZSCORE_POPULATION", "ZSCORE_POPULATION"),
            ("CS_STD", "CS_STD_SAMPLE"),
            ("CS_STD_SAMPLE", "CS_STD_SAMPLE"),
            ("CS_STD_POPULATION", "CS_STD_POPULATION"),
            ("MEAN", "MEAN"),
            ("KURT", "KURT_SAMPLE"),
            ("KURT_BIASED", "KURT_BIASED"),
            ("MEDIAN", "MEDIAN"),
            ("SKEW", "SKEW_SAMPLE"),
            ("SKEW_BIASED", "SKEW_BIASED"),
        ),
        min_args=1,
        max_args=1,
        panel_handler_key="cross_sectional",
    ),
    FrameMaterializerCapability(
        "call",
        "cross_sectional_scale",
        (("CS_SCALE", "CS_SCALE"), ("SCALE", "CS_SCALE")),
        min_args=1,
        max_args=2,
        panel_handler_key="cross_sectional_scale",
    ),
    FrameMaterializerCapability(
        "call",
        "cross_sectional_quantile",
        (("CS_QUANTILE", "CS_QUANTILE"),),
        min_args=2,
        max_args=2,
        panel_handler_key="cross_sectional_quantile",
    ),
    # Only ``provider: external`` fields are routed locally; every Qlib field
    # leaf resolves to a Qlib boundary before this table is consulted.
    FrameMaterializerCapability("field", "external_field", panel_handler_key="external_field"),
    FrameMaterializerCapability(
        "call",
        "industry_neutralize",
        (("INDUSTRY_NEUTRALIZE", "INDUSTRY_NEUTRALIZE"),),
        min_args=2,
        max_args=2,
        panel_handler_key="industry_neutralize",
    ),
    FrameMaterializerCapability(
        "call",
        "frame_rolling",
        (
            ("EMA", "EMA"),
            ("RMA", "RMA"),
            ("WMA", "WMA"),
            ("MEAN", "Mean"),
            ("STD", "Std"),
            ("VAR", "Var"),
            ("SUM", "Sum"),
            ("TS_MEAN", "Mean"),
            ("TS_STD", "Std"),
            ("TS_VAR", "Var"),
            ("TS_SUM", "Sum"),
            ("TS_MAX", "Max"),
            ("TS_MIN", "Min"),
            ("TS_RANK", "Rank"),
            ("TS_MAD", "Mad"),
            ("TS_MAD_MEDIAN", "MedianMad"),
            ("TS_MEDIAN", "Median"),
            ("TS_KURT", "Kurt"),
            ("TS_KURT_BIASED", "BiasedKurt"),
            ("TS_SKEW", "Skew"),
            ("TS_SKEW_BIASED", "BiasedSkew"),
            ("TS_ARGMAX", "ArgMax"),
            ("TS_ARGMIN", "ArgMin"),
            ("TS_ARGMAX_FROM_START", "ArgMaxFromStart"),
            ("TS_ARGMIN_FROM_START", "ArgMinFromStart"),
        ),
        min_args=2,
        max_args=2,
    ),
    FrameMaterializerCapability(
        "call",
        "time_regression",
        (
            ("TS_SLOPE", "beta"),
            ("TS_RSQUARE", "rsquare"),
            ("TS_RESI", "residual"),
        ),
        min_args=2,
        max_args=2,
        panel_handler_key="time_regression",
    ),
    FrameMaterializerCapability(
        "call",
        "smoothed_moving_average",
        (("SMA", "SMA"),),
        min_args=3,
        max_args=3,
    ),
    FrameMaterializerCapability(
        "call",
        "ewm_adjusted",
        (("SMA_EWM_ADJUSTED", "SMA_EWM_ADJUSTED"),),
        min_args=3,
        max_args=3,
    ),
    FrameMaterializerCapability(
        "call",
        "linear_decay",
        (("DECAY_LINEAR", "DECAY_LINEAR"),),
        min_args=2,
        max_args=2,
    ),
    FrameMaterializerCapability(
        "call",
        "rolling_product",
        (("TS_PRODUCT", "TS_PRODUCT"),),
        min_args=2,
        max_args=2,
        panel_handler_key="rolling_product",
    ),
    FrameMaterializerCapability(
        "call",
        "exponential_decay_wma",
        (("WMA_EXP_DECAY", "WMA_EXP_DECAY"),),
        min_args=3,
        max_args=3,
    ),
    FrameMaterializerCapability(
        "call",
        "exponential_decay_wma_0p9",
        (("WMA_EXP_DECAY_0P9", "WMA_EXP_DECAY_0P9"),),
        min_args=2,
        max_args=2,
    ),
    FrameMaterializerCapability(
        "call",
        "pair_rolling",
        (("TS_CORR", "corr"), ("TS_COVARIANCE", "cov")),
        min_args=3,
        max_args=3,
    ),
    FrameMaterializerCapability(
        "call",
        "pair_regression",
        (("REGRESSION_BETA", "beta"), ("REGRESI", "residual")),
        min_args=3,
        max_args=3,
        panel_handler_key="pair_regression",
    ),
    FrameMaterializerCapability(
        "call",
        "sequence_regression",
        (
            ("REGRESSION_BETA_SEQUENCE", "beta"),
            ("REGRESSION_RESIDUAL_SEQUENCE", "residual"),
        ),
        min_args=3,
        max_args=3,
        panel_handler_key="sequence_regression",
    ),
    FrameMaterializerCapability(
        "call",
        "sequence_rolling",
        (
            ("TS_CORR_SEQUENCE", "corr"),
            ("TS_COVARIANCE_SEQUENCE", "cov"),
        ),
        min_args=2,
        max_args=2,
        panel_handler_key="sequence_rolling",
    ),
    FrameMaterializerCapability(
        "call", "lag", (("DELAY", "DELAY"), ("DELTA", "DELTA")), min_args=2, max_args=2
    ),
    FrameMaterializerCapability("call", "rolling_zscore", (("TS_ZSCORE", "TS_ZSCORE"),), 2, 2),
    FrameMaterializerCapability(
        "call", "rolling_quantile", (("TS_QUANTILE", "TS_QUANTILE"),), 3, 3
    ),
    FrameMaterializerCapability(
        "call",
        "pct_change",
        (
            ("TS_PCTCHANGE", "propagate"),
            ("TS_PCTCHANGE_ZERO_FILL", "zero_fill"),
        ),
        2,
        2,
    ),
    FrameMaterializerCapability(
        "call",
        "local_function",
        (
            ("ABS", "ABS"),
            ("SIGN", "SIGN"),
            ("LOG", "LOG"),
            ("LOG1P", "LOG1P"),
            ("SQRT", "SQRT"),
            ("EXP", "EXP"),
            ("FLOOR", "FLOOR"),
        ),
        min_args=1,
        max_args=1,
        panel_handler_key="elementwise_unary",
        scalar_handler_key="unary",
    ),
    FrameMaterializerCapability(
        "call",
        "local_function",
        (("POW", "POW"), ("MAX", "MAX"), ("MIN", "MIN")),
        min_args=2,
        max_args=2,
        panel_handler_key="elementwise_binary",
        scalar_handler_key="binary",
    ),
)


# Generic AST handlers have the same keyed-panel value contract for either
# numeric backend. Backend-specific rolling capabilities are declared below.
_GENERIC_PANEL_CAPABILITIES = tuple(
    NumericBackendCapability(
        backend,
        capability.node_kind,
        capability.panel_handler_key,
        capability.operators,
        capability.min_args,
        capability.max_args,
    )
    for backend in ("numpy", "pandas")
    for capability in FRAME_MATERIALIZER_CAPABILITIES
    if capability.panel_handler_key is not None
)


def _capability_for_handler(handler_key: str) -> FrameMaterializerCapability:
    """Return the first materializer capability registered to a handler key."""
    return next(
        capability
        for capability in FRAME_MATERIALIZER_CAPABILITIES
        if capability.handler_key == handler_key
    )


def _numeric_capability_from_materializer(
    backend: str,
    materializer_handler_key: str,
    *,
    numeric_handler_key: str | None = None,
    excluded_operators: frozenset[str] = frozenset(),
) -> NumericBackendCapability:
    """Project one local materializer declaration into a numeric capability."""
    capability = _capability_for_handler(materializer_handler_key)
    return NumericBackendCapability(
        backend,
        capability.node_kind,
        numeric_handler_key or materializer_handler_key,
        tuple(operator for operator in capability.operators if operator not in excluded_operators),
        capability.min_args,
        capability.max_args,
    )


# These operators intentionally reuse backend-independent matrix handlers even
# when the requested numeric backend is pandas. Everything else declared by
# frame_rolling is projected automatically onto the pandas rolling kernel.
_PANDAS_SHARED_PANEL_CALL_HANDLERS = {
    "RMA": "wilder_rma",
    "TS_ARGMAX": "rolling_argmax",
    "TS_ARGMIN": "rolling_argmin",
    "TS_ARGMAX_FROM_START": "rolling_argmax_from_start",
    "TS_ARGMIN_FROM_START": "rolling_argmin_from_start",
    "TS_ZSCORE": "rolling_zscore",
    "DELAY": "delay",
    "DELTA": "delta",
}
_PANDAS_SHARED_ROLLING_OPERATORS = frozenset(
    operator
    for operator in _PANDAS_SHARED_PANEL_CALL_HANDLERS
    if operator in _capability_for_handler("frame_rolling").operators
)

NUMERIC_BACKEND_CAPABILITIES: tuple[NumericBackendCapability, ...] = (
    NumericBackendCapability("numpy", "literal", "literal"),
    NumericBackendCapability("pandas", "literal", "literal"),
    *_GENERIC_PANEL_CAPABILITIES,
    _numeric_capability_from_materializer(
        "pandas",
        "frame_rolling",
        numeric_handler_key="pandas_rolling",
        excluded_operators=_PANDAS_SHARED_ROLLING_OPERATORS,
    ),
    _numeric_capability_from_materializer(
        "pandas",
        "exponential_decay_wma",
        numeric_handler_key="pandas_exponential_decay_wma",
    ),
    _numeric_capability_from_materializer(
        "pandas",
        "exponential_decay_wma_0p9",
        numeric_handler_key="pandas_exponential_decay_wma",
    ),
    _numeric_capability_from_materializer(
        "pandas",
        "pair_rolling",
        numeric_handler_key="pandas_pair_rolling",
    ),
    _numeric_capability_from_materializer(
        "pandas",
        "rolling_quantile",
        numeric_handler_key="pandas_rolling_quantile",
    ),
    _numeric_capability_from_materializer(
        "pandas",
        "pct_change",
        numeric_handler_key="pandas_pct_change",
    ),
    *(
        NumericBackendCapability("pandas", "call", handler_key, (operator,), 2, 2)
        for operator, handler_key in _PANDAS_SHARED_PANEL_CALL_HANDLERS.items()
    ),
    NumericBackendCapability("numpy", "call", "wilder_rma", ("RMA",), 2, 2),
    NumericBackendCapability("numpy", "call", "smoothed_moving_average", ("SMA",), 3, 3),
    NumericBackendCapability("pandas", "call", "smoothed_moving_average", ("SMA",), 3, 3),
    NumericBackendCapability("numpy", "call", "ewm_adjusted", ("SMA_EWM_ADJUSTED",), 3, 3),
    NumericBackendCapability("pandas", "call", "ewm_adjusted", ("SMA_EWM_ADJUSTED",), 3, 3),
    NumericBackendCapability("numpy", "call", "linear_decay", ("DECAY_LINEAR",), 2, 2),
    NumericBackendCapability("pandas", "call", "linear_decay", ("DECAY_LINEAR",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_mean", ("TS_MEAN",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_sum", ("TS_SUM",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_std", ("TS_STD",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_var", ("TS_VAR",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_skew", ("TS_SKEW",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_skew_biased", ("TS_SKEW_BIASED",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_kurt", ("TS_KURT",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_kurt_biased", ("TS_KURT_BIASED",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_max", ("TS_MAX",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_min", ("TS_MIN",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_argmax", ("TS_ARGMAX",), 2, 2),
    NumericBackendCapability("numpy", "call", "rolling_argmin", ("TS_ARGMIN",), 2, 2),
    NumericBackendCapability(
        "numpy", "call", "rolling_argmax_from_start", ("TS_ARGMAX_FROM_START",), 2, 2
    ),
    NumericBackendCapability(
        "numpy", "call", "rolling_argmin_from_start", ("TS_ARGMIN_FROM_START",), 2, 2
    ),
    NumericBackendCapability("numpy", "call", "rolling_zscore", ("TS_ZSCORE",), 2, 2),
    NumericBackendCapability("numpy", "call", "delay", ("DELAY",), 2, 2),
    NumericBackendCapability("numpy", "call", "delta", ("DELTA",), 2, 2),
)


def frame_materializer_for(
    node_kind: str,
    operator: str | None = None,
    num_children: int | None = None,
) -> FrameMaterializerCapability | None:
    """Return the sole declared materializer capability for one AST node."""
    matches = [
        capability
        for capability in FRAME_MATERIALIZER_CAPABILITIES
        if capability.matches(node_kind, operator, num_children)
    ]
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous frame materializer capability for "
            f"{node_kind!r}/{operator!r}/{num_children!r}: "
            f"{[capability.handler_key for capability in matches]!r}."
        )
    return matches[0] if matches else None


def numeric_backend_capability_for(
    backend: str,
    node_kind: str,
    operator: str | None = None,
    num_children: int | None = None,
) -> NumericBackendCapability | None:
    """Return the declared numeric implementation for one local AST node."""
    matches = [
        capability
        for capability in NUMERIC_BACKEND_CAPABILITIES
        if capability.matches(backend, node_kind, operator, num_children)
    ]
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous numeric backend capability for "
            f"{backend!r}/{node_kind!r}/{operator!r}/{num_children!r}."
        )
    return matches[0] if matches else None


def qlib_delegated_missing_semantics_capability_for(
    qlib_operator: str,
) -> QlibDelegatedMissingSemanticsCapability | None:
    """Return the verified missing-semantics contract for one Qlib operator."""
    matches = [
        capability
        for capability in QLIB_DELEGATED_MISSING_SEMANTICS_CAPABILITIES
        if capability.matches(qlib_operator)
    ]
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous Qlib missing-semantics capability for {qlib_operator!r}.")
    return matches[0] if matches else None


# Compatibility exports for existing callers.  They are projections of the
# capability table, never independently maintained execution allow-lists.
CROSS_SECTIONAL_OPERATORS = _capability_for_handler("cross_sectional").operators
NATIVE_CALL_OPERATORS = ("SKEW", "SKEW_BIASED")
NATIVE_PAIR_ROLLING_OPERATORS = _capability_for_handler("pair_rolling").operators
LOCAL_FUNCTION_OPERATORS = _capability_for_handler("local_function").operators
FRAME_ROLLING_OPERATORS = _capability_for_handler("frame_rolling").operators

# Compatibility projection for callers that dispatch the local rolling handler.
# Values are handler operation names, not Qlib operator names (for example,
# ``TS_MEDIAN -> Median`` while Qlib's public expression operator is ``Med``).
FRAME_ROLLING_HANDLER_ALIASES = dict(_capability_for_handler("frame_rolling").operator_aliases)

FRAME_MATERIALIZER_OPERATORS = frozenset(
    capability_operator
    for capability in FRAME_MATERIALIZER_CAPABILITIES
    if capability.node_kind == "call"
    for capability_operator in capability.operators
)
FRAME_MATERIALIZER_HANDLER_KEYS = frozenset(
    capability.handler_key for capability in FRAME_MATERIALIZER_CAPABILITIES
)


__all__ = [
    "CROSS_SECTIONAL_OPERATORS",
    "FRAME_MATERIALIZER_CAPABILITIES",
    "FRAME_MATERIALIZER_HANDLER_KEYS",
    "FRAME_MATERIALIZER_OPERATORS",
    "FRAME_ROLLING_HANDLER_ALIASES",
    "FRAME_ROLLING_OPERATORS",
    "FrameMaterializerCapability",
    "LOCAL_FUNCTION_OPERATORS",
    "NUMERIC_BACKEND_CAPABILITIES",
    "NATIVE_CALL_OPERATORS",
    "QLIB_DELEGATED_MISSING_SEMANTICS_CAPABILITIES",
    "QlibDelegatedMissingSemanticsCapability",
    "NATIVE_PAIR_ROLLING_OPERATORS",
    "NumericBackendCapability",
    "frame_materializer_for",
    "numeric_backend_capability_for",
    "qlib_delegated_missing_semantics_capability_for",
]
