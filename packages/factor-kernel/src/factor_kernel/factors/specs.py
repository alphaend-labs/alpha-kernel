"""Shared dataclasses for the formal factor engine."""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from hashlib import sha256
from types import MappingProxyType
from typing import Any, TypeAlias

from factor_kernel.backtest_api.contracts import (
    QLIB_DAILY_BACKEND,
    DailyBacktestRequest,
)
from factor_kernel.semantics import CANONICAL_DAILY_V1, FactorEvaluationPolicy

FACTOR_PERFORMANCE_API_VERSION = "factor_performance/v1"
FACTOR_PORTFOLIO_API_VERSION = "factor_portfolio/v1"
DEFAULT_FACTOR_PERFORMANCE_METRIC_NAMES = (
    "rankic_mean",
    "rankic_std",
    "rankic_ir",
    "rankic_positive_ratio",
    "cumulative_rankic_final",
)
DEFAULT_LAYERED_PERFORMANCE_METRIC_NAMES = (
    "benchmark_annualized_return",
    "spread_annualized_return",
    "spread_annualized_volatility",
    "spread_max_drawdown",
    "spread_sharpe",
    "spread_win_rate",
    "top_annualized_excess_return",
    "top_annualized_return",
    "top_annualized_volatility",
    "top_information_ratio",
    "top_max_drawdown",
    "top_sharpe",
    "top_tracking_error",
    "top_turnover",
    "top_win_rate",
)


def _freeze_json_value(value: Any, *, path: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must not contain non-finite floats.")
        return value
    if isinstance(value, Mapping):
        invalid_keys = [key for key in value if not isinstance(key, str)]
        if invalid_keys:
            raise TypeError(f"{path} keys must be strings, got {type(invalid_keys[0]).__name__}.")
        frozen = {
            key: _freeze_json_value(value[key], path=f"{path}.{key}") for key in sorted(value)
        }
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json_value(item, path=f"{path}[{index}]") for index, item in enumerate(value)
        )
    raise TypeError(f"{path} must contain only JSON-compatible values, got {type(value).__name__}.")


def _thaw_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json_value(item) for item in value]
    return value


def _normalize_metric_names(
    values: tuple[str, ...] | list[str] | None,
    *,
    field_name: str,
    default: tuple[str, ...],
    allowed: tuple[str, ...],
    aliases: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    alias_map = aliases or {}
    normalized = tuple(
        alias_map.get(name, name)
        for name in (str(value).strip().lower() for value in (values or default))
    )
    if any(not value for value in normalized):
        raise ValueError(f"{field_name} must not contain empty metric names.")
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{field_name} must not contain duplicate metric names.")
    unknown = sorted(set(normalized) - set(allowed))
    if unknown:
        raise ValueError(f"Unsupported {field_name}: {unknown}.")
    return normalized


@dataclass(frozen=True)
class FactorSpec:
    """A normalized factor definition independent of any legacy agent pipeline."""

    factor_id: str
    factor_name: str
    expression: str
    source_row: int | None = None
    source_file: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "factor_name": self.factor_name,
            "expression": self.expression,
            "source_row": self.source_row,
            "source_file": self.source_file,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class FactorRunSpec:
    """Runtime data window and backend configuration for factor evaluation."""

    provider_uri: str
    market: str
    start_time: str
    end_time: str
    freq: str = "day"
    region: str = "cn"
    evaluation_policy: FactorEvaluationPolicy = CANONICAL_DAILY_V1
    history_policy: str = "provider_extended_window"
    history_start_time: str | None = None
    execution_backend: str = "pandas"

    def __post_init__(self) -> None:
        if self.history_policy not in {
            "provider_extended_window",
            "instrument_observation_continuity",
        }:
            raise ValueError(
                "history_policy must be 'provider_extended_window' or "
                f"'instrument_observation_continuity', got {self.history_policy!r}."
            )
        if (
            self.history_policy == "instrument_observation_continuity"
            and not self.history_start_time
        ):
            raise ValueError(
                "instrument_observation_continuity requires an explicit history_start_time."
            )
        if self.execution_backend not in {"pandas", "numpy", "torch"}:
            raise ValueError(
                "execution_backend must be one of 'pandas', 'numpy', or 'torch', "
                f"got {self.execution_backend!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_uri": self.provider_uri,
            "market": self.market,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "freq": self.freq,
            "region": self.region,
            "evaluation_policy": self.evaluation_policy.to_dict(),
            "history_policy": self.history_policy,
            "history_start_time": self.history_start_time,
            "execution_backend": self.execution_backend,
        }


@dataclass(frozen=True)
class FactorEvaluationSpec:
    """Versioned public contract for layered factor performance evaluation."""

    horizon: str = "1d"
    factor_sign: float = 1.0
    layers: int = 10
    top_k: int = 1
    trade_delay: int = 1
    preprocess: Mapping[str, Any] = field(default_factory=dict)
    target_col: str | None = None
    split_col: str = "split"
    model_name: str | None = None
    run_id: str = "factor_run"
    long_only: bool = True
    factor_metric_names: tuple[str, ...] | None = DEFAULT_FACTOR_PERFORMANCE_METRIC_NAMES
    layered_metric_names: tuple[str, ...] | None = DEFAULT_LAYERED_PERFORMANCE_METRIC_NAMES
    tradability_filter: Mapping[str, Any] = field(default_factory=dict)
    api_version: str = FACTOR_PERFORMANCE_API_VERSION

    def __post_init__(self) -> None:
        if self.api_version != FACTOR_PERFORMANCE_API_VERSION:
            raise ValueError(f"Unsupported factor performance api_version: {self.api_version!r}.")
        horizon = str(self.horizon).strip().lower()
        if re.fullmatch(r"[1-9]\d*d", horizon) is None:
            raise ValueError(
                "horizon must be a positive integer number of days such as '1d' or '5d'."
            )
        object.__setattr__(self, "horizon", horizon)
        target_col = f"label_{horizon}" if self.target_col is None else str(self.target_col).strip()
        if not target_col:
            raise ValueError("target_col must not be empty when provided.")
        object.__setattr__(self, "target_col", target_col)
        for field_name in ("split_col", "run_id"):
            value = str(getattr(self, field_name)).strip()
            if not value:
                raise ValueError(f"{field_name} must not be empty.")
            object.__setattr__(self, field_name, value)
        factor_sign = float(self.factor_sign)
        if not math.isfinite(factor_sign) or factor_sign == 0.0:
            raise ValueError("factor_sign must be finite and non-zero.")
        object.__setattr__(self, "factor_sign", factor_sign)
        if isinstance(self.layers, bool) or not isinstance(self.layers, int) or self.layers < 2:
            raise ValueError("layers must be an integer greater than or equal to 2.")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise ValueError("top_k must be an integer.")
        if self.top_k <= 0 or self.top_k > self.layers:
            raise ValueError("top_k must be in [1, layers].")
        if isinstance(self.trade_delay, bool) or not isinstance(self.trade_delay, int):
            raise ValueError("trade_delay must be an integer.")
        if self.trade_delay < 0:
            raise ValueError("trade_delay must be non-negative.")
        if not isinstance(self.long_only, bool):
            raise TypeError("long_only must be a bool.")
        if self.model_name is not None:
            model_name = str(self.model_name).strip()
            if not model_name:
                raise ValueError("model_name must be non-empty when provided.")
            object.__setattr__(self, "model_name", model_name)
        if not isinstance(self.preprocess, Mapping):
            raise TypeError("preprocess must be a mapping.")
        if not isinstance(self.tradability_filter, Mapping):
            raise TypeError("tradability_filter must be a mapping.")
        object.__setattr__(
            self,
            "preprocess",
            _freeze_json_value(self.preprocess, path="preprocess"),
        )
        object.__setattr__(
            self,
            "tradability_filter",
            _freeze_json_value(self.tradability_filter, path="tradability_filter"),
        )
        object.__setattr__(
            self,
            "factor_metric_names",
            _normalize_metric_names(
                self.factor_metric_names,
                field_name="factor_metric_names",
                default=DEFAULT_FACTOR_PERFORMANCE_METRIC_NAMES,
                allowed=DEFAULT_FACTOR_PERFORMANCE_METRIC_NAMES,
                aliases={"icir": "rankic_ir"},
            ),
        )
        object.__setattr__(
            self,
            "layered_metric_names",
            _normalize_metric_names(
                self.layered_metric_names,
                field_name="layered_metric_names",
                default=DEFAULT_LAYERED_PERFORMANCE_METRIC_NAMES,
                allowed=DEFAULT_LAYERED_PERFORMANCE_METRIC_NAMES,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "api_version": self.api_version,
            "horizon": self.horizon,
            "factor_sign": self.factor_sign,
            "layers": self.layers,
            "top_k": self.top_k,
            "trade_delay": self.trade_delay,
            "preprocess": _thaw_json_value(self.preprocess),
            "target_col": self.target_col,
            "split_col": self.split_col,
            "model_name": self.model_name,
            "run_id": self.run_id,
            "long_only": self.long_only,
            "factor_metric_names": list(self.factor_metric_names),
            "layered_metric_names": list(self.layered_metric_names),
            "tradability_filter": _thaw_json_value(self.tradability_filter),
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.to_dict(),
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"sha256:{sha256(payload).hexdigest()}"

    def __hash__(self) -> int:
        return int(self.fingerprint.removeprefix("sha256:")[:16], 16)


@dataclass(frozen=True)
class FactorPortfolioEvaluationSpec:
    """Factor-to-Qlib adapter layered on the public daily backtest request."""

    backtest_request: DailyBacktestRequest | Mapping[str, Any]
    factor_sign: float = 1.0
    preprocess: Mapping[str, Any] = field(default_factory=dict)
    api_version: str = FACTOR_PORTFOLIO_API_VERSION
    _backtest_request_declaration: Mapping[str, Any] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.api_version != FACTOR_PORTFOLIO_API_VERSION:
            raise ValueError(f"Unsupported factor portfolio api_version: {self.api_version!r}.")
        request = self.backtest_request
        if isinstance(request, Mapping):
            request = DailyBacktestRequest.from_dict(request)
            object.__setattr__(self, "backtest_request", request)
        if not isinstance(request, DailyBacktestRequest):
            raise TypeError("backtest_request must be a DailyBacktestRequest or mapping.")
        if request.backend != QLIB_DAILY_BACKEND:
            raise ValueError(
                "factor_portfolio/v1 requires backtest_request.backend='qlib_daily_v1'."
            )
        if request.signal_kind != "factor_value":
            raise ValueError(
                "factor_portfolio/v1 requires backtest_request.signal_kind='factor_value'."
            )
        factor_sign = float(self.factor_sign)
        if not math.isfinite(factor_sign) or factor_sign == 0.0:
            raise ValueError("factor_sign must be finite and non-zero.")
        object.__setattr__(self, "factor_sign", factor_sign)
        if not isinstance(self.preprocess, Mapping):
            raise TypeError("preprocess must be a mapping.")
        object.__setattr__(
            self,
            "preprocess",
            _freeze_json_value(self.preprocess, path="preprocess"),
        )
        object.__setattr__(
            self,
            "_backtest_request_declaration",
            _freeze_json_value(
                request.to_dict(),
                path="backtest_request",
            ),
        )

    @property
    def horizon(self) -> str:
        return "1d"

    @property
    def top_k(self) -> int:
        assert isinstance(self.backtest_request, DailyBacktestRequest)
        return self.backtest_request.strategy.topk

    @property
    def trade_delay(self) -> int:
        assert isinstance(self.backtest_request, DailyBacktestRequest)
        return self.backtest_request.signal_lag_sessions

    def to_dict(self) -> dict[str, Any]:
        return {
            "api_version": self.api_version,
            "factor_sign": self.factor_sign,
            "preprocess": _thaw_json_value(self.preprocess),
            "backtest_request": _thaw_json_value(self._backtest_request_declaration),
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.to_dict(),
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"sha256:{sha256(payload).hexdigest()}"

    def __hash__(self) -> int:
        return int(self.fingerprint.removeprefix("sha256:")[:16], 16)


@dataclass(frozen=True)
class FactorLibraryReport:
    """Audit information produced while loading a factor library."""

    source_file: str
    required_columns: list[str]
    optional_columns: list[str]
    duplicate_expression_policy: str
    duplicate_name_policy: str
    num_input_rows: int
    num_specs: int
    duplicate_expression_groups: list[dict[str, Any]] = field(default_factory=list)
    duplicate_name_groups: list[dict[str, Any]] = field(default_factory=list)
    deduplicated_rows: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "required_columns": self.required_columns,
            "optional_columns": self.optional_columns,
            "duplicate_expression_policy": self.duplicate_expression_policy,
            "duplicate_name_policy": self.duplicate_name_policy,
            "num_input_rows": self.num_input_rows,
            "num_specs": self.num_specs,
            "duplicate_expression_groups": self.duplicate_expression_groups,
            "duplicate_name_groups": self.duplicate_name_groups,
            "deduplicated_rows": self.deduplicated_rows,
        }


@dataclass(frozen=True)
class CanonicalRewriteArgument:
    """Reference one positional argument of a canonical rewrite call."""

    index: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("Canonical rewrite argument indexes must be non-negative.")


@dataclass(frozen=True)
class CanonicalRewriteLiteral:
    """Literal token emitted by a canonical rewrite template."""

    value: str


@dataclass(frozen=True)
class CanonicalRewriteCall:
    """Canonical operator call emitted by a rewrite template."""

    operator: str
    arguments: tuple[CanonicalRewriteNode, ...]


@dataclass(frozen=True)
class CanonicalRewriteBinary:
    """Canonical infix expression emitted by a rewrite template."""

    operator: str
    left: CanonicalRewriteNode
    right: CanonicalRewriteNode


@dataclass(frozen=True)
class CanonicalRewriteComparison:
    """Canonical comparison emitted by a rewrite template."""

    operator: str
    left: CanonicalRewriteNode
    right: CanonicalRewriteNode


@dataclass(frozen=True)
class CanonicalRewriteLogical:
    """Canonical logical expression emitted by a rewrite template."""

    operator: str
    values: tuple[CanonicalRewriteNode, ...]


@dataclass(frozen=True)
class CanonicalRewriteTernary:
    """Canonical ternary expression emitted by a rewrite template."""

    condition: CanonicalRewriteNode
    true_value: CanonicalRewriteNode
    false_value: CanonicalRewriteNode


CanonicalRewriteNode: TypeAlias = (
    CanonicalRewriteArgument
    | CanonicalRewriteLiteral
    | CanonicalRewriteCall
    | CanonicalRewriteBinary
    | CanonicalRewriteComparison
    | CanonicalRewriteLogical
    | CanonicalRewriteTernary
)


@dataclass(frozen=True)
class CanonicalRewriteTemplate:
    """Structured, backend-neutral expansion for one rewrite operator."""

    root: CanonicalRewriteNode

    def __post_init__(self) -> None:
        indexes = self.argument_indexes
        if indexes != frozenset(range(self.arity)):
            raise ValueError(
                "Canonical rewrite template arguments must be contiguous from zero; "
                f"got {sorted(indexes)!r}."
            )

    @property
    def argument_indexes(self) -> frozenset[int]:
        """Return the positional argument indexes referenced by this template."""
        return frozenset(_canonical_rewrite_argument_indexes(self.root))

    @property
    def arity(self) -> int:
        return max(self.argument_indexes, default=-1) + 1

    @classmethod
    def from_expression(cls, expression: str) -> CanonicalRewriteTemplate:
        """Compile a declarative primitive rewrite expression into a template."""
        source = _canonical_rewrite_template_source(expression)
        try:
            root = ast.parse(source, mode="eval").body
        except SyntaxError as exc:
            raise ValueError(f"Invalid canonical rewrite expression: {expression!r}.") from exc
        return cls(_canonical_rewrite_template_node(root, source))

    def apply(self, arguments: list[str]) -> str | None:
        if len(arguments) != self.arity:
            return None
        return _render_canonical_rewrite_node(self.root, tuple(arguments))

    def to_dict(self) -> dict[str, Any]:
        return _canonical_rewrite_node_to_dict(self.root)


def _canonical_rewrite_argument_indexes(node: CanonicalRewriteNode) -> set[int]:
    if isinstance(node, CanonicalRewriteArgument):
        return {node.index}
    if isinstance(node, CanonicalRewriteLiteral):
        return set()
    if isinstance(node, CanonicalRewriteCall):
        return set().union(
            *(_canonical_rewrite_argument_indexes(argument) for argument in node.arguments)
        )
    if isinstance(node, CanonicalRewriteBinary):
        return _canonical_rewrite_argument_indexes(node.left) | _canonical_rewrite_argument_indexes(
            node.right
        )
    if isinstance(node, CanonicalRewriteComparison):
        return _canonical_rewrite_argument_indexes(node.left) | _canonical_rewrite_argument_indexes(
            node.right
        )
    if isinstance(node, CanonicalRewriteLogical):
        return set().union(*(_canonical_rewrite_argument_indexes(value) for value in node.values))
    if isinstance(node, CanonicalRewriteTernary):
        return (
            _canonical_rewrite_argument_indexes(node.condition)
            | _canonical_rewrite_argument_indexes(node.true_value)
            | _canonical_rewrite_argument_indexes(node.false_value)
        )
    raise TypeError(f"Unsupported canonical rewrite node: {node!r}.")


def _render_canonical_rewrite_node(
    node: CanonicalRewriteNode,
    arguments: tuple[str, ...],
) -> str:
    if isinstance(node, CanonicalRewriteArgument):
        return arguments[node.index]
    if isinstance(node, CanonicalRewriteLiteral):
        return node.value
    if isinstance(node, CanonicalRewriteCall):
        rendered = ", ".join(
            _render_canonical_rewrite_node(argument, arguments) for argument in node.arguments
        )
        return f"{node.operator}({rendered})"
    if isinstance(node, CanonicalRewriteBinary):
        left = _render_canonical_rewrite_operand(node.left, arguments)
        right = _render_canonical_rewrite_operand(node.right, arguments)
        return f"({left} {node.operator} {right})"
    if isinstance(node, CanonicalRewriteComparison):
        left = _render_canonical_rewrite_operand(node.left, arguments)
        right = _render_canonical_rewrite_operand(node.right, arguments)
        return f"({left} {node.operator} {right})"
    if isinstance(node, CanonicalRewriteLogical):
        rendered = [_render_canonical_rewrite_operand(value, arguments) for value in node.values]
        return f"({f' {node.operator} '.join(rendered)})"
    if isinstance(node, CanonicalRewriteTernary):
        condition = _render_canonical_rewrite_node(node.condition, arguments)
        true_value = _render_canonical_rewrite_node(node.true_value, arguments)
        false_value = _render_canonical_rewrite_node(node.false_value, arguments)
        return f"(({condition}) ? ({true_value}) : ({false_value}))"
    raise TypeError(f"Unsupported canonical rewrite node: {node!r}.")


def _render_canonical_rewrite_operand(
    node: CanonicalRewriteNode,
    arguments: tuple[str, ...],
) -> str:
    """Render an infix operand without allowing a substituted argument to rebind."""
    rendered = _render_canonical_rewrite_node(node, arguments)
    if isinstance(node, CanonicalRewriteArgument):
        return f"({rendered})"
    return rendered


def _canonical_rewrite_node_to_dict(node: CanonicalRewriteNode) -> dict[str, Any]:
    if isinstance(node, CanonicalRewriteArgument):
        return {"kind": "argument", "index": node.index}
    if isinstance(node, CanonicalRewriteLiteral):
        return {"kind": "literal", "value": node.value}
    if isinstance(node, CanonicalRewriteCall):
        return {
            "kind": "call",
            "operator": node.operator,
            "arguments": [_canonical_rewrite_node_to_dict(argument) for argument in node.arguments],
        }
    if isinstance(node, CanonicalRewriteBinary):
        return {
            "kind": "binary",
            "operator": node.operator,
            "left": _canonical_rewrite_node_to_dict(node.left),
            "right": _canonical_rewrite_node_to_dict(node.right),
        }
    if isinstance(node, CanonicalRewriteComparison):
        return {
            "kind": "comparison",
            "operator": node.operator,
            "left": _canonical_rewrite_node_to_dict(node.left),
            "right": _canonical_rewrite_node_to_dict(node.right),
        }
    if isinstance(node, CanonicalRewriteLogical):
        return {
            "kind": "logical",
            "operator": node.operator,
            "values": [_canonical_rewrite_node_to_dict(value) for value in node.values],
        }
    if isinstance(node, CanonicalRewriteTernary):
        return {
            "kind": "ternary",
            "condition": _canonical_rewrite_node_to_dict(node.condition),
            "true_value": _canonical_rewrite_node_to_dict(node.true_value),
            "false_value": _canonical_rewrite_node_to_dict(node.false_value),
        }
    raise TypeError(f"Unsupported canonical rewrite node: {node!r}.")


_TEMPLATE_ARGUMENT = "__canonical_rewrite_argument__"
_TEMPLATE_ARGUMENT_PATTERN = re.compile(r"\$(\d+)\b")
_TEMPLATE_BINARY_OPERATORS: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
}
_TEMPLATE_COMPARISON_OPERATORS: dict[type[ast.cmpop], str] = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}
_TEMPLATE_LOGICAL_OPERATORS: dict[type[ast.boolop], str] = {
    ast.And: "&&",
    ast.Or: "||",
}


def _canonical_rewrite_template_source(expression: str) -> str:
    source = str(expression).strip()
    if not source:
        raise ValueError("Canonical rewrite expression must not be empty.")
    return _TEMPLATE_ARGUMENT_PATTERN.sub(rf"{_TEMPLATE_ARGUMENT}(\1)", source)


def _canonical_rewrite_template_node(
    node: ast.expr,
    source: str,
) -> CanonicalRewriteNode:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == _TEMPLATE_ARGUMENT
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, int)
    ):
        return CanonicalRewriteArgument(node.args[0].value)
    if isinstance(node, ast.Constant):
        literal = ast.get_source_segment(source, node)
        if literal is None:
            raise ValueError("Unable to preserve a canonical rewrite literal.")
        return CanonicalRewriteLiteral(literal)
    if isinstance(node, ast.Name) and node.id.lower() in {"true", "false", "nan", "null"}:
        return CanonicalRewriteLiteral(node.id)
    if isinstance(node, ast.BinOp):
        operator = _TEMPLATE_BINARY_OPERATORS.get(type(node.op))
        if operator is None:
            raise ValueError(f"Unsupported canonical rewrite binary operator: {node.op!r}.")
        return CanonicalRewriteBinary(
            operator,
            _canonical_rewrite_template_node(node.left, source),
            _canonical_rewrite_template_node(node.right, source),
        )
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Canonical rewrite comparisons cannot be chained.")
        operator = _TEMPLATE_COMPARISON_OPERATORS.get(type(node.ops[0]))
        if operator is None:
            raise ValueError(f"Unsupported canonical rewrite comparison: {node.ops[0]!r}.")
        return CanonicalRewriteComparison(
            operator,
            _canonical_rewrite_template_node(node.left, source),
            _canonical_rewrite_template_node(node.comparators[0], source),
        )
    if isinstance(node, ast.BoolOp):
        operator = _TEMPLATE_LOGICAL_OPERATORS.get(type(node.op))
        if operator is None:
            raise ValueError(f"Unsupported canonical rewrite logical operator: {node.op!r}.")
        return CanonicalRewriteLogical(
            operator,
            tuple(_canonical_rewrite_template_node(value, source) for value in node.values),
        )
    if isinstance(node, ast.IfExp):
        return CanonicalRewriteTernary(
            _canonical_rewrite_template_node(node.test, source),
            _canonical_rewrite_template_node(node.body, source),
            _canonical_rewrite_template_node(node.orelse, source),
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.keywords:
            raise ValueError("Canonical rewrite calls do not support keyword arguments.")
        if node.func.id == "IF":
            if len(node.args) != 3:
                raise ValueError("Canonical rewrite IF form requires exactly three arguments.")
            return CanonicalRewriteTernary(
                _canonical_rewrite_template_node(node.args[0], source),
                _canonical_rewrite_template_node(node.args[1], source),
                _canonical_rewrite_template_node(node.args[2], source),
            )
        return CanonicalRewriteCall(
            node.func.id.upper(),
            tuple(_canonical_rewrite_template_node(argument, source) for argument in node.args),
        )
    raise ValueError(f"Unsupported canonical rewrite expression node: {node!r}.")


def compile_canonical_rewrite_templates(
    specs: Iterable[OperatorSpec],
) -> tuple[OperatorSpec, ...]:
    """Compile declared lowering expressions for every operator that provides one."""
    compiled: list[OperatorSpec] = []
    for spec in specs:
        expression = spec.canonical_lowering_expression
        if expression is None:
            compiled.append(spec)
            continue
        if spec.execution != "rewrite":
            raise RuntimeError(
                f"Canonical rewrite expression targets a non-rewrite operator: {spec.name!r}."
            )
        if spec.canonical_lowering is not None:
            raise RuntimeError(
                f"Operator {spec.name!r} declares both a rewrite expression and template."
            )
        template = CanonicalRewriteTemplate.from_expression(expression)
        if (
            spec.min_args is not None
            and spec.max_args is not None
            and (spec.min_args != template.arity or spec.max_args != template.arity)
        ):
            raise RuntimeError(
                f"Canonical rewrite expression differs from the operator signature: {spec.name!r}."
            )
        compiled.append(replace(spec, canonical_lowering=template))
    return tuple(compiled)


@dataclass(frozen=True)
class RollingDropMissingSemantics:
    """Observable mechanics for a rolling primitive that skips missing members."""

    clock: str
    output: str

    def __post_init__(self) -> None:
        _validate_semantic_choice("clock", self.clock, {"factual_rows", "valid_observations"})
        _validate_semantic_choice("output", self.output, {"emit_reduction", "require_current"})

    def to_dict(self) -> dict[str, str]:
        return {
            "model": "rolling",
            "members": "drop_missing",
            "clock": self.clock,
            "output": self.output,
        }


@dataclass(frozen=True)
class RollingPropagateMissingSemantics:
    """Rolling behavior whose missing member makes the whole reduction missing."""

    def to_dict(self) -> dict[str, str]:
        return {
            "model": "rolling",
            "members": "propagate_missing",
        }


RollingMissingSemantics: TypeAlias = RollingDropMissingSemantics | RollingPropagateMissingSemantics


@dataclass(frozen=True)
class RecursiveMissingSemantics:
    """Missing-observation mechanics for one recursive primitive."""

    transition: str
    output: str
    eligibility: str

    def __post_init__(self) -> None:
        _validate_semantic_choice("transition", self.transition, {"hold", "decay"})
        _validate_semantic_choice("output", self.output, {"mask", "emit_state"})
        _validate_semantic_choice(
            "eligibility", self.eligibility, {"rolling_valid", "cumulative_valid"}
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "model": "recursive",
            "transition": self.transition,
            "output": self.output,
            "eligibility": self.eligibility,
        }


OperatorMissingSemantics: TypeAlias = RollingMissingSemantics | RecursiveMissingSemantics


def _validate_semantic_choice(name: str, value: str, allowed: set[str]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)!r}, got {value!r}.")


@dataclass(frozen=True)
class OperatorSpec:
    """Static metadata for one expression operator."""

    name: str
    backend: str
    qlib_name: str | None
    arity: str
    support_level: str
    notes: str = ""
    min_args: int | None = None
    max_args: int | None = None
    argument_kinds: tuple[str, ...] = ()
    static_execution: str | None = None
    scope: str = ""
    description: str = ""
    window_semantics: str = "unknown"
    canonical_lowering_expression: str | None = None
    canonical_lowering: CanonicalRewriteTemplate | None = None
    min_window: int | None = None
    missing_semantics: OperatorMissingSemantics | None = None
    missing_semantics_source: str | None = None

    def __post_init__(self) -> None:
        if self.missing_semantics is not None and self.missing_semantics_source is not None:
            raise ValueError(
                f"Operator {self.name!r} cannot declare and inherit missing semantics."
            )

    @property
    def lower_before_planning(self) -> bool:
        """Return whether this operator expands before execution planning."""
        return self.canonical_lowering is not None

    @property
    def execution(self) -> str:
        """Canonical static execution route for audit and translation."""
        if self.static_execution is not None:
            return self.static_execution
        if self.backend in {"qlib", "rewrite"}:
            return self.backend
        if self.backend == "talib":
            return "talib"
        return "custom"

    @property
    def is_runnable(self) -> bool:
        return self.support_level in {"native", "pandas_post"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "backend": self.backend,
            "qlib_name": self.qlib_name,
            "arity": self.arity,
            "support_level": self.support_level,
            "notes": self.notes,
            "is_runnable": self.is_runnable,
            "min_args": self.min_args,
            "max_args": self.max_args,
            "argument_kinds": list(self.argument_kinds),
            "min_window": self.min_window,
            "execution": self.execution,
            "scope": self.scope,
            "description": self.description,
            "window_semantics": self.window_semantics,
            "missing_semantics": (
                self.missing_semantics.to_dict() if self.missing_semantics is not None else None
            ),
            "missing_semantics_source": self.missing_semantics_source,
            "lower_before_planning": self.lower_before_planning,
            "canonical_lowering_expression": self.canonical_lowering_expression,
            "canonical_lowering": (
                self.canonical_lowering.to_dict() if self.canonical_lowering is not None else None
            ),
        }


@dataclass(frozen=True)
class ExpressionAnalysis:
    """Regex-level registry coverage for a single expression.

    ``support_status`` describes whether the extracted operator names are known
    to the registry.  It does not assert that an entire nested expression is
    directly executable by Qlib; callers must use ``ExecutionPlan.status`` for
    that decision.
    """

    expression: str
    fields: list[str]
    operators: list[str]
    unsupported_operators: list[str]
    planned_operators: list[str]
    unknown_operators: list[str]
    support_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression": self.expression,
            "fields": self.fields,
            "operators": self.operators,
            "unsupported_operators": self.unsupported_operators,
            "planned_operators": self.planned_operators,
            "unknown_operators": self.unknown_operators,
            "support_status": self.support_status,
        }


@dataclass(frozen=True)
class TranslatedExpression:
    """Translated expression plus static analysis metadata."""

    raw_expression: str
    qlib_expression: str | None
    analysis: ExpressionAnalysis
    execution_plan: Any | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_expression": self.raw_expression,
            "qlib_expression": self.qlib_expression,
            "analysis": self.analysis.to_dict(),
            "execution_plan": (
                self.execution_plan.to_dict()
                if hasattr(self.execution_plan, "to_dict")
                else self.execution_plan
            ),
        }


@dataclass(frozen=True)
class FactorSupportReport:
    """Static support status for one factor."""

    factor_id: str
    factor_name: str
    expression: str
    analysis: ExpressionAnalysis

    @property
    def support_status(self) -> str:
        return self.analysis.support_status

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "factor_name": self.factor_name,
            **self.analysis.to_dict(),
        }


@dataclass(frozen=True)
class BatchOperatorSupportReport:
    """Static operator coverage report for a factor batch."""

    total_factors: int
    supported_factors: int
    unsupported_factors: int
    operator_counts: dict[str, int]
    unsupported_operator_counts: dict[str, int]
    by_factor: list[FactorSupportReport]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_factors": self.total_factors,
            "supported_factors": self.supported_factors,
            "unsupported_factors": self.unsupported_factors,
            "operator_counts": self.operator_counts,
            "unsupported_operator_counts": self.unsupported_operator_counts,
            "by_factor": [item.to_dict() for item in self.by_factor],
        }


@dataclass
class FactorEvaluationResult:
    """Runtime result for one factor expression."""

    spec: FactorSpec
    status: str
    panel: Any | None = None
    error: str | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_id": self.spec.factor_id,
            "factor_name": self.spec.factor_name,
            "expression": self.spec.expression,
            "status": self.status,
            "error": self.error,
            "stats": self.stats,
        }


@dataclass
class FactorBatchEvaluationResult:
    """Runtime result for a factor batch."""

    results: list[FactorEvaluationResult]
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def success_count(self) -> int:
        return sum(1 for item in self.results if item.status == "success")

    @property
    def failure_count(self) -> int:
        return len(self.results) - self.success_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_factors": len(self.results),
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "stats": self.stats,
            "results": [item.to_dict() for item in self.results],
        }


@dataclass
class FactorPortfolioBacktestResult:
    """Factor signal plus portfolio_v1 backtest result."""

    prediction_df: Any
    backtest_result: Any
    signal_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_stats": self.signal_stats,
            "metrics": getattr(self.backtest_result, "metrics", {}),
            "diagnostics": getattr(self.backtest_result, "diagnostics", {}),
            "qlib_compatible_metrics": getattr(self.backtest_result, "qlib_compatible_metrics", {}),
        }


@dataclass
class FactorLayeredBacktestResult:
    """Signal diagnostics from factor values without executable portfolio simulation."""

    prediction_df: Any
    factor_metrics: dict[str, float]
    rankic_df: Any
    layered_metrics: dict[str, float]
    layer_returns: Any
    portfolio_curve: Any
    signal_stats: dict[str, Any] = field(default_factory=dict)
    evaluation_spec: dict[str, Any] = field(default_factory=dict)
    evaluation_spec_fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluation_spec": self.evaluation_spec,
            "evaluation_spec_fingerprint": self.evaluation_spec_fingerprint,
            "signal_stats": self.signal_stats,
            "factor_metrics": self.factor_metrics,
            "layered_metrics": self.layered_metrics,
        }


@dataclass(frozen=True)
class FactorPerformanceRecord:
    """One flattened performance row for correlation and reporting."""

    values: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.values)


__all__ = [
    "BatchOperatorSupportReport",
    "ExpressionAnalysis",
    "FactorBatchEvaluationResult",
    "DEFAULT_FACTOR_PERFORMANCE_METRIC_NAMES",
    "DEFAULT_LAYERED_PERFORMANCE_METRIC_NAMES",
    "FACTOR_PERFORMANCE_API_VERSION",
    "FACTOR_PORTFOLIO_API_VERSION",
    "FactorEvaluationResult",
    "FactorEvaluationSpec",
    "FactorLayeredBacktestResult",
    "FactorLibraryReport",
    "FactorPerformanceRecord",
    "FactorPortfolioBacktestResult",
    "FactorPortfolioEvaluationSpec",
    "FactorRunSpec",
    "FactorSpec",
    "FactorSupportReport",
    "OperatorMissingSemantics",
    "OperatorSpec",
    "RecursiveMissingSemantics",
    "RollingDropMissingSemantics",
    "RollingMissingSemantics",
    "RollingPropagateMissingSemantics",
    "TranslatedExpression",
]
