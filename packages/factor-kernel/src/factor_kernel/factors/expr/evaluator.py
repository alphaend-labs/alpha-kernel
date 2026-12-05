"""Evaluate formal factor expressions against Qlib or injected test backends."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.data.qlib import (
    QlibMarketUniverse,
    init_qlib,
    load_qlib_features,
    load_qlib_universe,
)

from ..external_fields import (
    EXTERNAL_FIELD_TEMPLATE_EXPRESSION,
    ExternalFieldSet,
    is_external_field,
)
from ..panel import (
    PanelDomain,
    PanelDomainInterner,
    PanelValue,
    align_panel_values,
    panel_value_from_long,
    panel_values_from_long,
)
from ..specs import (
    ExpressionAnalysis,
    FactorBatchEvaluationResult,
    FactorEvaluationResult,
    FactorRunSpec,
    FactorSpec,
    RecursiveMissingSemantics,
    RollingDropMissingSemantics,
)
from .capabilities import (
    NUMERIC_BACKEND_CAPABILITIES,
    frame_materializer_for,
    numeric_backend_capability_for,
)
from .definedness import (
    DefinednessMaskInterner,
    UniverseMembership,
    active_universe_membership,
    cumulative_any,
    definedness_rule,
    lagged,
    window_any,
)
from .execution_plan import (
    ExecutionPlan,
    ExecutionPlanNode,
    _try_evaluate_numeric_scalar_node,
    build_execution_plan,
)
from .expression_language import normalize_expression_language
from .matrix_materializer import (
    matrix_cross_sectional_group_demean,
    matrix_cross_sectional_kurtosis,
    matrix_cross_sectional_mean,
    matrix_cross_sectional_median,
    matrix_cross_sectional_quantile,
    matrix_cross_sectional_rank,
    matrix_cross_sectional_scale,
    matrix_cross_sectional_skew,
    matrix_cross_sectional_std,
    matrix_cross_sectional_zscore,
    matrix_delay,
    matrix_ewm_adjusted,
    matrix_linear_decay,
    matrix_pair_regression,
    matrix_rolling_argmax,
    matrix_rolling_argmax_from_start,
    matrix_rolling_argmin,
    matrix_rolling_argmin_from_start,
    matrix_rolling_kurt,
    matrix_rolling_kurt_biased,
    matrix_rolling_max,
    matrix_rolling_mean,
    matrix_rolling_min,
    matrix_rolling_product,
    matrix_rolling_skew,
    matrix_rolling_skew_biased,
    matrix_rolling_std,
    matrix_rolling_sum,
    matrix_rolling_var,
    matrix_rolling_zscore,
    matrix_sequence_regression,
    matrix_sequence_rolling,
    matrix_smoothed_moving_average,
    matrix_wilder_rma,
)
from .operator_plan import FactorOperatorPlan, _build_operator_plan_from_execution_plan
from .operators import DEFAULT_OPERATOR_REGISTRY, OperatorRegistry, analyze_operator_usage
from .pandas_panel_materializer import (
    PANDAS_PAIR_ROLLING_IMPLEMENTATIONS,
    PANDAS_REQUIRE_CURRENT_ROLLING_IMPLEMENTATIONS,
    PANDAS_ROLLING_IMPLEMENTATIONS,
    pandas_exponential_decay_wma,
    pandas_pair_rolling,
    pandas_pct_change,
    pandas_rolling_quantile,
    pandas_rolling_unary,
)
from .panel_materializer import (
    panel_binary,
    panel_comparison,
    panel_condition,
    panel_elementwise_unary,
    panel_logical,
    panel_not,
    panel_select,
    panel_unary,
)
from .provider_batch import (
    ProviderBoundaryRequest,
    ProviderFetchGroup,
    ProviderScopeKey,
    group_provider_requests,
    provider_boundary_request,
)
from .source_profiles import (
    SourceProfile,
    SourceProfileRef,
    resolve_source_profile,
    source_profile_declaration_from_value,
)
from .translator import translate_to_qlib_expression

QlibExpressionEvaluator = Callable[[str, FactorRunSpec], pd.DataFrame]

_FACTOR_EVALUATOR_CACHE_VERSION = "factor_evaluator_v11"


class ExpressionEvaluationBlockedError(ValueError):
    """Raised when planning proves that public evaluation cannot proceed."""

    def __init__(self, reason_code: str, reason_detail: str) -> None:
        super().__init__(f"{reason_code}: {reason_detail}")
        self.reason_code = reason_code
        self.reason_detail = reason_detail


@dataclass(frozen=True)
class FactorSpecExecutionContext:
    """Resolved expression contract shared by every FactorSpec consumer."""

    expression_language: str
    source_profile: SourceProfile | None


@dataclass(frozen=True)
class _PreparedFactorEvaluation:
    """One factor's shared static, runtime, and diagnostic planning snapshot."""

    spec: FactorSpec
    context: FactorSpecExecutionContext
    execution_plan: ExecutionPlan
    resolved_plan: ExecutionPlan | None
    resolution_error: Exception | None
    analysis: ExpressionAnalysis
    operator_plan: FactorOperatorPlan


@dataclass(frozen=True)
class _FactorPreparationFailure:
    """Deferred batch preparation failure preserving factor-order semantics."""

    error: Exception


@dataclass(frozen=True)
class _PanelValueStats:
    """Output statistics computed before the public long materialization."""

    num_rows: int
    num_dates: int
    num_instruments: int
    missing_ratio: float
    inf_ratio: float


@dataclass(frozen=True)
class _ExecutionOutput:
    """One finalized public frame plus optional panel-native statistics."""

    value_frame: pd.DataFrame
    panel_stats: _PanelValueStats | None = None


@dataclass(frozen=True)
class _ProviderRequestKey:
    """Exact Qlib boundary identity derived from the fusion scope."""

    expression: str
    scope_key: ProviderScopeKey


@dataclass(frozen=True)
class _BatchNodeCandidateKey:
    """Potentially shared node identity available before provider scope resolution."""

    node_signature: tuple[Any, ...]
    run_spec_json: str
    required_history_lookback: int
    source_profile_name: str | None
    source_profile_version: str | None
    source_profile_fingerprint: str | None


@dataclass(frozen=True)
class _BatchNodeRequestKey:
    """One structurally identical local node under an exact execution contract."""

    node_signature: tuple[Any, ...]
    run_spec_json: str
    required_history_lookback: int
    provider_run_spec_json: str
    source_profile_name: str | None
    source_profile_version: str | None
    source_profile_fingerprint: str | None


@dataclass(frozen=True)
class _BatchExecutionGraphNode:
    """One scoped node in the explicit union graph for a factor batch."""

    key: _BatchNodeCandidateKey
    node: ExecutionPlanNode
    dependencies: tuple[_BatchNodeCandidateKey, ...]
    required_history_lookback: int
    source_profile_name: str | None
    source_profile_version: str | None
    source_profile_fingerprint: str | None


@dataclass
class _BatchExecutionGraph:
    """Children-first union DAG built from all ready local batch plans."""

    nodes: dict[_BatchNodeCandidateKey, _BatchExecutionGraphNode]
    topological_order: tuple[_BatchNodeCandidateKey, ...]
    roots: tuple[_BatchNodeCandidateKey, ...]
    consumer_counts: Counter[_BatchNodeCandidateKey]
    shared_local_nodes: set[_BatchNodeCandidateKey]

    @property
    def edge_count(self) -> int:
        return sum(len(node.dependencies) for node in self.nodes.values())


@dataclass
class _BatchEvaluationState:
    """Process-local successful boundary and node caches for one factor batch."""

    provider_values: dict[_ProviderRequestKey, PanelValue] = field(default_factory=dict)
    provider_errors: dict[_ProviderRequestKey, Exception] = field(default_factory=dict)
    provider_prefetched_requests: set[_ProviderRequestKey] = field(default_factory=set)
    provider_consumed_requests: set[_ProviderRequestKey] = field(default_factory=set)
    provider_history_start_times: dict[int, str] = field(default_factory=dict)
    expression_cache_miss_paths: set[Path] = field(default_factory=set)
    domain_interner: PanelDomainInterner = field(default_factory=PanelDomainInterner)
    definedness_masks: DefinednessMaskInterner = field(default_factory=DefinednessMaskInterner)
    provider_universes: dict[
        tuple[str, ...], tuple[QlibMarketUniverse, UniverseMembership | None]
    ] = field(default_factory=dict)
    panel_crop_domains: dict[tuple[int, int, int], PanelDomain] = field(default_factory=dict)
    execution_graph: _BatchExecutionGraph | None = None
    shared_node_candidates: set[_BatchNodeCandidateKey] = field(default_factory=set)
    node_values: dict[_BatchNodeRequestKey, PanelValue] = field(default_factory=dict)
    node_value_bytes: dict[_BatchNodeRequestKey, int] = field(default_factory=dict)
    remaining_node_consumers: Counter[_BatchNodeCandidateKey] = field(default_factory=Counter)
    completed_graph_nodes: set[_BatchNodeCandidateKey] = field(default_factory=set)
    graph_node_errors: dict[_BatchNodeCandidateKey, Exception] = field(default_factory=dict)
    graph_node_request_keys: dict[_BatchNodeCandidateKey, _BatchNodeRequestKey] = field(
        default_factory=dict
    )
    served_node_consumers: Counter[_BatchNodeCandidateKey] = field(default_factory=Counter)
    active_graph_node: _BatchNodeCandidateKey | None = None
    provider_cache_hits: int = 0
    provider_cache_misses: int = 0
    provider_scope_groups: int = 0
    provider_physical_calls: int = 0
    provider_multi_field_calls: int = 0
    provider_single_field_calls: int = 0
    provider_expressions_requested: int = 0
    provider_expressions_fused: int = 0
    provider_split_retry_calls: int = 0
    provider_single_fallback_calls: int = 0
    provider_fusion_fallback_count: int = 0
    provider_query_seconds: float = 0.0
    provider_response_bytes: int = 0
    provider_domain_builds: int = 0
    provider_domain_cache_hits: int = 0
    provider_domain_cache_misses: int = 0
    provider_domain_build_seconds: float = 0.0
    provider_domain_resident_bytes: int = 0
    provider_domain_peak_resident_bytes: int = 0
    provider_value_resident_bytes: int = 0
    provider_value_peak_resident_bytes: int = 0
    panel_alignment_fast_path: int = 0
    panel_alignment_materialized: int = 0
    panel_alignment_seconds: float = 0.0
    boundary_long_to_panel_seconds: float = 0.0
    boundary_panel_to_long_seconds: float = 0.0
    final_materialized_bytes: int = 0
    node_value_cache_hits: int = 0
    node_value_cache_misses: int = 0
    node_value_cache_resident_bytes: int = 0
    node_value_cache_peak_resident_bytes: int = 0
    node_value_cache_peak_entries: int = 0
    external_field_coverage: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.execution_graph is None:
            return
        self.shared_node_candidates = set(self.execution_graph.shared_local_nodes)
        self.remaining_node_consumers = self.execution_graph.consumer_counts.copy()


def resolve_factor_spec_execution_context(
    spec: FactorSpec,
    *,
    source_profile: SourceProfileRef | None = None,
) -> FactorSpecExecutionContext:
    """Resolve one spec's language and verified source-profile contract.

    A caller-supplied profile and a persisted factor declaration must agree.
    Silently preferring one would make the same factor evaluate differently in
    batch, comparison, and direct evaluator paths.
    """
    metadata = spec.metadata if isinstance(spec.metadata, dict) else {}
    expression_language = normalize_expression_language(
        metadata.get("expression_language") or metadata.get("expression_lang") or "canonical"
    )
    declared = source_profile_declaration_from_value(metadata.get("source_profile"))
    declared_profile = resolve_source_profile(declared) if declared is not None else None
    explicit_profile = (
        resolve_source_profile(source_profile) if source_profile is not None else None
    )
    if (
        declared_profile is not None
        and explicit_profile is not None
        and declared_profile.declaration() != explicit_profile.declaration()
    ):
        raise ValueError(
            f"Factor {spec.factor_id!r} declares source profile {declared_profile.name!r}, "
            f"which conflicts with explicit profile {explicit_profile.name!r}."
        )
    resolved_profile = explicit_profile or declared_profile
    if resolved_profile is not None and expression_language != "canonical":
        raise ValueError(
            f"Factor {spec.factor_id!r} selects source profile {resolved_profile.name!r} but "
            f"uses expression_language={expression_language!r}; source profiles require canonical."
        )
    return FactorSpecExecutionContext(
        expression_language=expression_language,
        source_profile=resolved_profile,
    )


def evaluate_factor_expression(
    expression: str,
    run_spec: FactorRunSpec,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    expression_language: str = "canonical",
    source_profile: SourceProfileRef | None = None,
    qlib_evaluator: QlibExpressionEvaluator | None = None,
    cache_dir: str | Path | None = None,
    external_fields: ExternalFieldSet | dict[str, pd.DataFrame] | None = None,
    _batch_state: _BatchEvaluationState | None = None,
) -> pd.DataFrame:
    """Evaluate one expression when its execution plan is ready.

    The public evaluator intentionally shares its readiness gate with
    ``ExecutionPlan``.  Experimental native helpers may remain in this module
    for unit-level development, but an operator marked planned or unsupported
    is never silently made public merely because a helper happens to exist.
    """
    execution_plan = build_execution_plan(
        expression,
        registry=registry,
        expression_language=expression_language,
        source_profile=source_profile,
    )
    if execution_plan.evaluation_status != "ready":
        raise ExpressionEvaluationBlockedError(
            execution_plan.evaluation_reason_code or "expression_not_evaluable",
            execution_plan.evaluation_reason_detail or "Expression cannot be evaluated.",
        )
    resolved_plan = execution_plan.resolve(run_spec)
    return _evaluate_execution_plan(
        execution_plan,
        resolved_plan,
        run_spec,
        qlib_evaluator=qlib_evaluator,
        cache_dir=cache_dir,
        batch_state=_batch_state,
        external_fields=ExternalFieldSet.coerce(external_fields),
    ).value_frame


def _evaluate_execution_plan(
    execution_plan: ExecutionPlan,
    resolved_plan: ExecutionPlan,
    run_spec: FactorRunSpec,
    *,
    qlib_evaluator: QlibExpressionEvaluator | None,
    cache_dir: str | Path | None,
    batch_state: _BatchEvaluationState | None,
    external_fields: ExternalFieldSet | None = None,
) -> _ExecutionOutput:
    """Execute one prepared static/resolved plan pair."""
    if execution_plan.evaluation_status != "ready":
        raise ExpressionEvaluationBlockedError(
            execution_plan.evaluation_reason_code or "expression_not_evaluable",
            execution_plan.evaluation_reason_detail or "Expression cannot be evaluated.",
        )
    if resolved_plan.runtime_status != "ready":
        raise ExpressionEvaluationBlockedError(
            resolved_plan.runtime_reason_code or "expression_not_evaluable",
            resolved_plan.runtime_reason_detail or "Expression cannot be evaluated for this run.",
        )
    if resolved_plan.numeric_backend_status != "ready":
        raise ExpressionEvaluationBlockedError(
            resolved_plan.numeric_backend_reason_code or "numeric_backend_unavailable",
            resolved_plan.numeric_backend_reason_detail
            or "Expression has no implementation for the requested numeric backend.",
        )
    normalized_expression = str(
        execution_plan.normalized_expression or execution_plan.raw_expression
    ).strip()
    missing_semantics_contract = _execution_missing_semantics_contract(resolved_plan.root)
    # The on-disk expression cache is keyed by expression and run spec only;
    # caller-supplied external values are not part of that key, so a plan
    # reading them neither reads nor writes the cache.
    if _plan_uses_external_fields(execution_plan):
        cache_dir = None
    # Neither is the run's universe membership, an internal input for now.
    if active_universe_membership() is not None:
        cache_dir = None
    if cache_dir is not None and qlib_evaluator is None:
        cache_path = _expression_cache_path(
            normalized_expression,
            run_spec,
            cache_dir,
            expression_language=execution_plan.expression_language,
            missing_semantics_contract=missing_semantics_contract,
        )
        if batch_state is None or cache_path not in batch_state.expression_cache_miss_paths:
            cached = _read_expression_cache(
                normalized_expression,
                run_spec,
                cache_dir,
                expression_language=execution_plan.expression_language,
                missing_semantics_contract=missing_semantics_contract,
                source_profile=execution_plan.source_profile,
                source_profile_version=execution_plan.source_profile_version,
                source_profile_fingerprint=execution_plan.source_profile_fingerprint,
            )
            if cached is not None:
                return _ExecutionOutput(cached)

    required_history_lookback = resolved_plan.required_history_lookback()
    effective_qlib_evaluator = qlib_evaluator or _evaluate_qlib_expression
    ctx = _EvalContext(
        run_spec=run_spec,
        qlib_evaluator=effective_qlib_evaluator,
        required_history_lookback=required_history_lookback,
        provider_run_spec=_resolved_provider_run_spec(
            run_spec,
            required_history_lookback,
            use_provider_calendar=qlib_evaluator is None,
            batch_state=batch_state,
        ),
        source_profile_name=execution_plan.source_profile,
        source_profile_version=execution_plan.source_profile_version,
        source_profile_fingerprint=execution_plan.source_profile_fingerprint,
        batch_state=batch_state,
        production_provider=(
            qlib_evaluator is None
            and effective_qlib_evaluator is _DEFAULT_QLIB_EXPRESSION_EVALUATOR
        ),
        external_fields=external_fields,
    )
    if execution_plan.expression_language == "qlib":
        value_df = _evaluate_qlib_boundary(normalized_expression, ctx.qlib_run_spec, ctx)
        value_df = _restrict_frame_to_universe(value_df, ctx)
        value_df = _apply_evaluation_policy(value_df, run_spec)
        output = _ExecutionOutput(value_df)
    else:
        root_value = _restrict_root_to_universe(
            _evaluate_panel_plan_node(resolved_plan.root, ctx),
            ctx,
        )
        public_index = _panel_policy_output_index(root_value, run_spec)
        value = _apply_panel_evaluation_policy(
            root_value,
            run_spec,
            ctx=ctx,
        )
        panel_stats = _panel_value_stats(value)
        started = time.perf_counter()
        value_df = value.to_long(value_name="value")
        value_df.insert(0, "datetime", value_df.pop("datetime"))
        value_df.index = public_index
        elapsed = time.perf_counter() - started
        if batch_state is not None:
            batch_state.boundary_panel_to_long_seconds += elapsed
            batch_state.final_materialized_bytes += int(
                value_df.memory_usage(index=True, deep=False).sum()
            )
        output = _ExecutionOutput(value_df, panel_stats)
    if cache_dir is not None and qlib_evaluator is None:
        _write_expression_cache(
            value_df,
            normalized_expression,
            run_spec,
            cache_dir,
            expression_language=execution_plan.expression_language,
            missing_semantics_contract=missing_semantics_contract,
            source_profile=execution_plan.source_profile,
            source_profile_version=execution_plan.source_profile_version,
            source_profile_fingerprint=execution_plan.source_profile_fingerprint,
        )
    return output


def evaluate_factor(
    spec: FactorSpec,
    run_spec: FactorRunSpec,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    source_profile: SourceProfileRef | None = None,
    qlib_evaluator: QlibExpressionEvaluator | None = None,
    cache_dir: str | Path | None = None,
    external_fields: ExternalFieldSet | dict[str, pd.DataFrame] | None = None,
    _batch_state: _BatchEvaluationState | None = None,
) -> FactorEvaluationResult:
    """Evaluate one factor and return a formal long factor panel."""
    prepared = _prepare_factor_evaluation(
        spec,
        run_spec,
        registry=registry,
        source_profile=source_profile,
    )
    return _evaluate_prepared_factor(
        prepared,
        run_spec,
        qlib_evaluator=qlib_evaluator,
        cache_dir=cache_dir,
        batch_state=_batch_state,
        external_fields=ExternalFieldSet.coerce(external_fields),
    )


def _prepare_factor_evaluation(
    spec: FactorSpec,
    run_spec: FactorRunSpec,
    *,
    registry: OperatorRegistry,
    source_profile: SourceProfileRef | None,
) -> _PreparedFactorEvaluation:
    """Prepare every execution and audit view from one static plan."""
    context = resolve_factor_spec_execution_context(spec, source_profile=source_profile)
    expression_language = context.expression_language
    profile = context.source_profile
    execution_plan = build_execution_plan(
        spec.expression,
        registry=registry,
        expression_language=expression_language,
        source_profile=profile,
    )
    analysis = analyze_operator_usage(
        execution_plan.normalized_expression or spec.expression,
        registry=registry,
        expression_language=execution_plan.expression_language,
    )
    operator_plan = _build_operator_plan_from_execution_plan(
        execution_plan,
        registry=registry,
        analysis=analysis,
    )
    resolved_plan: ExecutionPlan | None = None
    resolution_error: Exception | None = None
    if execution_plan.evaluation_status == "ready":
        try:
            resolved_plan = execution_plan.resolve(run_spec)
        except Exception as exc:
            resolution_error = exc
    return _PreparedFactorEvaluation(
        spec=spec,
        context=context,
        execution_plan=execution_plan,
        resolved_plan=resolved_plan,
        resolution_error=resolution_error,
        analysis=analysis,
        operator_plan=operator_plan,
    )


def _evaluate_prepared_factor(
    prepared: _PreparedFactorEvaluation,
    run_spec: FactorRunSpec,
    *,
    qlib_evaluator: QlibExpressionEvaluator | None,
    cache_dir: str | Path | None,
    batch_state: _BatchEvaluationState | None,
    external_fields: ExternalFieldSet | None = None,
) -> FactorEvaluationResult:
    """Evaluate one prepared factor without rebuilding planning views."""
    spec = prepared.spec
    execution_plan = prepared.execution_plan
    analysis = prepared.analysis
    operator_plan = prepared.operator_plan
    if execution_plan.evaluation_status != "ready":
        return FactorEvaluationResult(
            spec=spec,
            status=execution_plan.evaluation_reason_code or "expression_not_evaluable",
            error=execution_plan.evaluation_reason_detail,
            stats={
                "analysis": analysis.to_dict(),
                "operator_plan": operator_plan.to_dict(),
                "execution_plan": execution_plan.to_dict(),
            },
        )

    try:
        if prepared.resolution_error is not None:
            raise prepared.resolution_error
        if prepared.resolved_plan is None:
            raise RuntimeError("Ready factor is missing its resolved execution plan.")
        execution_output = _evaluate_execution_plan(
            execution_plan,
            prepared.resolved_plan,
            run_spec,
            qlib_evaluator=qlib_evaluator,
            cache_dir=cache_dir,
            batch_state=batch_state,
            external_fields=external_fields,
        )
        value_df = execution_output.value_frame
    except Exception as exc:
        return FactorEvaluationResult(
            spec=spec,
            status="evaluation_error",
            error=repr(exc),
            stats={
                "analysis": analysis.to_dict(),
                "operator_plan": operator_plan.to_dict(),
                "execution_plan": execution_plan.to_dict(),
            },
        )

    panel = value_df
    panel.rename(columns={"value": "factor_value"}, inplace=True)
    panel.insert(2, "factor_id", spec.factor_id)
    panel.insert(3, "factor_name", spec.factor_name)
    panel_stats = execution_output.panel_stats
    stats = {
        "analysis": analysis.to_dict(),
        "operator_plan": operator_plan.to_dict(),
        "execution_plan": execution_plan.to_dict(),
        "num_rows": panel_stats.num_rows if panel_stats is not None else int(len(panel)),
        "num_dates": (
            panel_stats.num_dates if panel_stats is not None else int(panel["datetime"].nunique())
        ),
        "num_instruments": (
            panel_stats.num_instruments
            if panel_stats is not None
            else int(panel["instrument"].nunique())
        ),
        "missing_ratio": (
            panel_stats.missing_ratio
            if panel_stats is not None
            else float(panel["factor_value"].isna().mean())
            if len(panel)
            else 1.0
        ),
        "inf_ratio": (
            panel_stats.inf_ratio
            if panel_stats is not None
            else float(np.isinf(panel["factor_value"].to_numpy(dtype=float)).mean())
            if len(panel)
            else 0.0
        ),
        "cache_key": _expression_cache_key(
            execution_plan.normalized_expression or spec.expression,
            run_spec,
            expression_language=prepared.context.expression_language,
            missing_semantics_contract=_execution_missing_semantics_contract(
                prepared.resolved_plan.root
            ),
        )
        if cache_dir is not None and not _plan_uses_external_fields(execution_plan)
        else None,
        "external_fields": _external_field_inputs(execution_plan, external_fields),
    }
    return FactorEvaluationResult(spec=spec, status="success", panel=panel, stats=stats)


def evaluate_factor_batch(
    specs: list[FactorSpec],
    run_spec: FactorRunSpec,
    *,
    registry: OperatorRegistry = DEFAULT_OPERATOR_REGISTRY,
    continue_on_error: bool = True,
    source_profile: SourceProfileRef | None = None,
    qlib_evaluator: QlibExpressionEvaluator | None = None,
    cache_dir: str | Path | None = None,
    external_fields: ExternalFieldSet | dict[str, pd.DataFrame] | None = None,
) -> FactorBatchEvaluationResult:
    """Evaluate a list of factors with per-factor error capture.

    ``external_fields`` supplies ``provider: external`` registry fields (for
    example ``$industry`` or ``$benchmark_close``), which the Qlib provider does
    not serve.  A factor that reads one that was not supplied fails with
    ``missing_field_dependency``.  The batch ``stats`` record each supplied
    field's content digest and its coverage of the market observation domain.
    """
    external_field_set = ExternalFieldSet.coerce(external_fields)
    results: list[FactorEvaluationResult] = []
    prepared_factors: list[_PreparedFactorEvaluation | _FactorPreparationFailure] = []
    for spec in specs:
        try:
            prepared = _prepare_factor_evaluation(
                spec,
                run_spec,
                registry=registry,
                source_profile=source_profile,
            )
        except Exception as exc:
            prepared = _FactorPreparationFailure(error=exc)
        prepared_factors.append(prepared)

    execution_factors = prepared_factors
    expression_cache_miss_paths: set[Path] = set()
    if cache_dir is not None and qlib_evaluator is None:
        execution_factors = []
        for prepared in prepared_factors:
            cache_path = (
                None
                if isinstance(prepared, _PreparedFactorEvaluation)
                and _plan_uses_external_fields(prepared.execution_plan)
                else _prepared_expression_cache_path(prepared, run_spec, cache_dir)
            )
            if cache_path is not None and cache_path.is_file():
                continue
            execution_factors.append(prepared)
            if cache_path is not None:
                expression_cache_miss_paths.add(cache_path)
    execution_graph = _build_batch_execution_graph(
        execution_factors,
        run_spec,
    )
    batch_state = _BatchEvaluationState(
        expression_cache_miss_paths=expression_cache_miss_paths,
        execution_graph=execution_graph,
    )
    if continue_on_error and qlib_evaluator is None:
        try:
            provider_requests = _collect_batch_provider_requests(
                execution_factors,
                run_spec,
                execution_graph,
                batch_state,
            )
            _prefetch_provider_requests(provider_requests, batch_state)
        except Exception:
            # Planning/fetch optimization must not replace the existing
            # per-factor error boundary. Discard partial prefetch state before
            # falling back to lazy unary evaluation.
            batch_state.provider_values.clear()
            batch_state.provider_errors.clear()
            batch_state.provider_prefetched_requests.clear()
            batch_state.provider_consumed_requests.clear()
            batch_state.provider_fusion_fallback_count += 1
    for prepared in prepared_factors:
        if isinstance(prepared, _FactorPreparationFailure):
            raise prepared.error
        result = _evaluate_prepared_factor(
            prepared,
            run_spec,
            qlib_evaluator=qlib_evaluator,
            cache_dir=cache_dir,
            batch_state=batch_state,
            external_fields=external_field_set,
        )
        results.append(result)
        if result.status != "success" and not continue_on_error:
            break
    return FactorBatchEvaluationResult(
        results=results,
        stats={
            "provider_cache_hits": batch_state.provider_cache_hits,
            "provider_cache_misses": batch_state.provider_cache_misses,
            "provider_scope_groups": batch_state.provider_scope_groups,
            "provider_physical_calls": batch_state.provider_physical_calls,
            "provider_multi_field_calls": batch_state.provider_multi_field_calls,
            "provider_single_field_calls": batch_state.provider_single_field_calls,
            "provider_expressions_requested": (batch_state.provider_expressions_requested),
            "provider_expressions_fused": batch_state.provider_expressions_fused,
            "provider_split_retry_calls": batch_state.provider_split_retry_calls,
            "provider_single_fallback_calls": (batch_state.provider_single_fallback_calls),
            "provider_fusion_fallback_count": (batch_state.provider_fusion_fallback_count),
            "provider_query_seconds": batch_state.provider_query_seconds,
            "provider_response_bytes": batch_state.provider_response_bytes,
            "provider_domain_builds": batch_state.provider_domain_builds,
            "definedness_mask_count": batch_state.definedness_masks.mask_count,
            "definedness_mask_resident_bytes": batch_state.definedness_masks.resident_bytes,
            "provider_domain_cache_hits": batch_state.provider_domain_cache_hits,
            "provider_domain_cache_misses": batch_state.provider_domain_cache_misses,
            "provider_domain_build_seconds": batch_state.provider_domain_build_seconds,
            "provider_domain_resident_bytes": batch_state.provider_domain_resident_bytes,
            "provider_domain_peak_resident_bytes": (
                batch_state.provider_domain_peak_resident_bytes
            ),
            "provider_value_resident_bytes": batch_state.provider_value_resident_bytes,
            "provider_value_peak_resident_bytes": (batch_state.provider_value_peak_resident_bytes),
            "panel_alignment_fast_path": batch_state.panel_alignment_fast_path,
            "panel_alignment_materialized": batch_state.panel_alignment_materialized,
            "panel_alignment_seconds": batch_state.panel_alignment_seconds,
            "boundary_long_to_panel_seconds": batch_state.boundary_long_to_panel_seconds,
            "boundary_panel_to_long_seconds": batch_state.boundary_panel_to_long_seconds,
            "final_materialized_bytes": batch_state.final_materialized_bytes,
            "batch_graph_nodes": len(execution_graph.nodes),
            "batch_graph_edges": execution_graph.edge_count,
            "batch_graph_roots": len(execution_graph.roots),
            "batch_graph_executed_nodes": len(batch_state.completed_graph_nodes),
            "batch_graph_failed_nodes": len(batch_state.graph_node_errors),
            "shared_node_candidates": len(batch_state.shared_node_candidates),
            # Compatibility-only projection for the removed DataFrame node cache.
            # No live counters back these keys: all six intentionally remain zero
            # to preserve the stats schema shape; no consumers are currently known.
            "frame_node_cache_hits": 0,
            "frame_node_cache_misses": 0,
            "frame_node_cache_entries": 0,
            "frame_node_cache_resident_bytes": 0,
            "frame_node_cache_peak_entries": 0,
            "frame_node_cache_peak_resident_bytes": 0,
            "node_value_cache_hits": batch_state.node_value_cache_hits,
            "node_value_cache_misses": batch_state.node_value_cache_misses,
            "node_value_cache_entries": len(batch_state.node_value_bytes),
            "node_value_cache_resident_bytes": batch_state.node_value_cache_resident_bytes,
            "node_value_cache_peak_entries": batch_state.node_value_cache_peak_entries,
            "node_value_cache_peak_resident_bytes": (
                batch_state.node_value_cache_peak_resident_bytes
            ),
            # Compatibility projection for downstream consumers of the old
            # NumPy-specific cache names. The canonical counters above are the
            # only maintained truth source.
            "matrix_node_cache_hits": batch_state.node_value_cache_hits,
            "matrix_node_cache_misses": batch_state.node_value_cache_misses,
            "matrix_node_cache_entries": len(batch_state.node_value_bytes),
            "matrix_node_cache_resident_bytes": batch_state.node_value_cache_resident_bytes,
            "matrix_node_cache_peak_entries": batch_state.node_value_cache_peak_entries,
            "matrix_node_cache_peak_resident_bytes": (
                batch_state.node_value_cache_peak_resident_bytes
            ),
            "node_cache_resident_bytes": batch_state.node_value_cache_resident_bytes,
            "node_cache_peak_resident_bytes": (batch_state.node_value_cache_peak_resident_bytes),
            "external_fields": {
                name: {
                    **manifest,
                    "coverage": batch_state.external_field_coverage.get(name),
                }
                for name, manifest in (
                    external_field_set.to_manifest() if external_field_set is not None else {}
                ).items()
            },
        },
    )


def _prepared_expression_cache_path(
    prepared: _PreparedFactorEvaluation | _FactorPreparationFailure,
    run_spec: FactorRunSpec,
    cache_dir: str | Path,
) -> Path | None:
    if isinstance(prepared, _FactorPreparationFailure):
        return None
    execution_plan = prepared.execution_plan
    resolved_plan = prepared.resolved_plan
    if (
        prepared.resolution_error is not None
        or execution_plan.evaluation_status != "ready"
        or resolved_plan is None
        or resolved_plan.runtime_status != "ready"
        or resolved_plan.numeric_backend_status != "ready"
    ):
        return None
    expression = str(execution_plan.normalized_expression or execution_plan.raw_expression).strip()
    return _expression_cache_path(
        expression,
        run_spec,
        cache_dir,
        expression_language=execution_plan.expression_language,
        missing_semantics_contract=_execution_missing_semantics_contract(resolved_plan.root),
    )


def apply_cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Apply percentile rank by date to a value frame."""
    out = _normalize_boundary_value_frame(df)
    out["value"] = out.groupby("datetime", sort=False)["value"].rank(pct=True, method="average")
    return out


def apply_cross_sectional_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the canonical sample-standard-deviation z-score by date."""
    return _apply_cross_sectional_zscore(df, ddof=1)


def apply_cross_sectional_zscore_population(df: pd.DataFrame) -> pd.DataFrame:
    """Apply an explicit population-standard-deviation z-score by date."""
    return _apply_cross_sectional_zscore(df, ddof=0)


def _apply_cross_sectional_zscore(df: pd.DataFrame, *, ddof: int) -> pd.DataFrame:
    """Apply z-score by date without overriding pandas' degenerate-group NaNs.

    Keep the grouped aggregation and index-aligned broadcast separate.  This
    follows the AlphaLoop/pandas source path exactly while preserving the
    source path's index-aligned broadcast and degenerate-group behavior.
    """
    out = _normalize_boundary_value_frame(df)
    grouped = out.groupby("datetime", sort=False)["value"]
    mean = grouped.transform("mean")
    std = grouped.transform("std", ddof=ddof)
    # A constant group can have a zero std while the independently accumulated
    # mean differs from each source value by one floating-point ulp.  Mask the
    # denominator explicitly so that this remains a missing z-score rather
    # than leaking a signed infinity into a parent expression.
    out["value"] = (out["value"] - mean) / std.where(std > 0)
    return out


def apply_cross_sectional_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Broadcast each date's cross-sectional mean back to every instrument."""
    out = _normalize_boundary_value_frame(df)
    out["value"] = out.groupby("datetime", sort=False)["value"].transform("mean")
    return out


def apply_cross_sectional_std(df: pd.DataFrame) -> pd.DataFrame:
    """Broadcast each date's explicit population std back to every instrument."""
    return _apply_cross_sectional_std(df, ddof=0)


def apply_cross_sectional_std_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Broadcast each date's sample std back to every instrument."""
    return _apply_cross_sectional_std(df, ddof=1)


def _apply_cross_sectional_std(df: pd.DataFrame, *, ddof: int) -> pd.DataFrame:
    """Broadcast one explicit cross-sectional standard-deviation convention."""
    out = _normalize_boundary_value_frame(df)
    out["value"] = out.groupby("datetime", sort=False)["value"].transform("std", ddof=ddof)
    return out


def _store_graph_node_value(
    state: _BatchEvaluationState,
    key: _BatchNodeRequestKey,
    value: PanelValue,
    *,
    retain_for_multiple_consumers: bool,
) -> None:
    state.node_values[key] = value
    if not retain_for_multiple_consumers:
        return
    resident_bytes = int(value.values.nbytes)
    state.node_value_bytes[key] = resident_bytes
    state.node_value_cache_resident_bytes += resident_bytes
    state.node_value_cache_peak_resident_bytes = max(
        state.node_value_cache_peak_resident_bytes,
        state.node_value_cache_resident_bytes,
    )
    state.node_value_cache_peak_entries = max(
        state.node_value_cache_peak_entries,
        len(state.node_value_bytes),
    )


def _release_graph_node_consumer(
    state: _BatchEvaluationState,
    candidate_key: _BatchNodeCandidateKey,
) -> None:
    remaining = state.remaining_node_consumers.get(candidate_key, 0)
    if remaining <= 0:
        return
    if (
        candidate_key in state.shared_node_candidates
        and candidate_key in state.graph_node_request_keys
    ):
        served = state.served_node_consumers[candidate_key]
        if served > 0:
            state.node_value_cache_hits += 1
        state.served_node_consumers[candidate_key] += 1
    if remaining > 1:
        state.remaining_node_consumers[candidate_key] = remaining - 1
        return

    del state.remaining_node_consumers[candidate_key]
    request_key = state.graph_node_request_keys.pop(candidate_key, None)
    if request_key is None:
        return
    state.node_values.pop(request_key, None)
    state.node_value_cache_resident_bytes -= state.node_value_bytes.pop(request_key, 0)


def _batch_graph_ancestor_keys(
    graph: _BatchExecutionGraph,
    root: _BatchNodeCandidateKey,
) -> set[_BatchNodeCandidateKey]:
    ancestors: set[_BatchNodeCandidateKey] = set()

    def visit(key: _BatchNodeCandidateKey) -> None:
        if key in ancestors:
            return
        ancestors.add(key)
        for dependency in graph.nodes[key].dependencies:
            visit(dependency)

    visit(root)
    return ancestors


def _reset_retryable_graph_nodes(
    state: _BatchEvaluationState,
    graph: _BatchExecutionGraph,
    ancestors: set[_BatchNodeCandidateKey],
) -> None:
    """Let a later consumer retry work that did not produce a cached value."""
    retryable = {
        key
        for key in ancestors
        if state.remaining_node_consumers.get(key, 0) > 0
        and key not in state.graph_node_request_keys
    }
    pending = list(retryable)
    while pending:
        key = pending.pop()
        for dependency in graph.nodes[key].dependencies:
            if dependency not in state.graph_node_request_keys:
                if dependency not in retryable:
                    retryable.add(dependency)
                    pending.append(dependency)
                if state.remaining_node_consumers.get(dependency, 0) <= 0:
                    state.remaining_node_consumers[dependency] = 1
    for key in retryable:
        state.completed_graph_nodes.discard(key)
        state.graph_node_errors.pop(key, None)


def _execute_batch_graph_root(
    candidate_key: _BatchNodeCandidateKey,
    ctx: _EvalContext,
) -> PanelValue:
    """Materialize one root's missing ancestor closure in deterministic topo order."""
    state = ctx.batch_state
    if state is None or state.execution_graph is None:
        raise RuntimeError("Batch graph execution requires an initialized batch state.")
    graph = state.execution_graph
    ancestors = _batch_graph_ancestor_keys(graph, candidate_key)
    for key in graph.topological_order:
        if key not in ancestors or key in state.completed_graph_nodes:
            continue
        graph_node = graph.nodes[key]
        dependency_error = next(
            (
                state.graph_node_errors[dependency]
                for dependency in graph_node.dependencies
                if dependency in state.graph_node_errors
            ),
            None,
        )
        state.active_graph_node = key
        try:
            if dependency_error is not None:
                raise dependency_error
            request_key = _batch_node_request_key(graph_node.node, ctx)
            value = _evaluate_panel_plan_node_uncached(graph_node.node, ctx)
            _store_graph_node_value(
                state,
                request_key,
                value,
                retain_for_multiple_consumers=graph.consumer_counts[key] > 1,
            )
            if key in state.shared_node_candidates:
                state.node_value_cache_misses += 1
            state.graph_node_request_keys[key] = request_key
        except Exception as exc:
            state.graph_node_errors[key] = exc
        finally:
            state.active_graph_node = None
            state.completed_graph_nodes.add(key)
            for dependency in graph_node.dependencies:
                _release_graph_node_consumer(state, dependency)

    error = state.graph_node_errors.get(candidate_key)
    if error is not None:
        _release_graph_node_consumer(state, candidate_key)
        _reset_retryable_graph_nodes(state, graph, ancestors)
        raise error
    request_key = state.graph_node_request_keys.get(candidate_key)
    if request_key is None:
        raise RuntimeError("Batch graph completed a root without a materialized value.")
    result = state.node_values[request_key]
    _release_graph_node_consumer(state, candidate_key)
    return result


def _evaluate_panel_plan_node(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    """Evaluate one node and record its value for the parent being materialized.

    The parent's definedness is derived from the values its handler actually
    consumed, so each panel value a handler reads is recorded under the child
    node that produced it.
    """
    value = _evaluate_panel_plan_node_unrecorded(node, ctx)
    if ctx.child_value_frames:
        ctx.child_value_frames[-1][id(node)] = value
    return value


def _evaluate_panel_plan_node_unrecorded(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    """Evaluate one resolved canonical AST with a panel-native local contract.

    The resolved plan selects NumPy, pandas, or a Qlib provider boundary for
    each node. All successful node values share the same ``PanelValue``
    representation, independent of the selected numeric backend.
    """
    if node.node_kind == "literal":
        raise ValueError("A bare numeric literal has no panel domain.")
    state = ctx.batch_state
    if state is not None and state.execution_graph is not None:
        candidate_key = _batch_node_candidate_key(node, ctx)
        if candidate_key in state.execution_graph.nodes:
            request_key = _batch_node_request_key(node, ctx)
            cached = state.node_values.get(request_key)
            if cached is not None:
                if state.active_graph_node is None:
                    _release_graph_node_consumer(state, candidate_key)
                return cached
            error = state.graph_node_errors.get(candidate_key)
            if error is not None:
                if state.active_graph_node is None:
                    _release_graph_node_consumer(state, candidate_key)
                raise error
            if state.active_graph_node is not None:
                raise RuntimeError(
                    f"Batch graph dependency was not materialized: {node.raw_expression!r}."
                )
            result = _execute_batch_graph_root(candidate_key, ctx)
            if not isinstance(result, PanelValue):
                raise TypeError("Panel batch graph returned a non-panel value.")
            return result

    cached = ctx.node_value_cache.get(node.raw_expression)
    if cached is not None:
        return cached
    result = _evaluate_panel_plan_node_uncached(node, ctx)
    ctx.node_value_cache[node.raw_expression] = result
    return result


def _evaluate_panel_plan_node_uncached(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    if node.numeric_backend == "blocked":
        raise ExpressionEvaluationBlockedError(
            node.numeric_backend_reason_code or "numeric_backend_unavailable",
            node.numeric_backend_reason_detail or f"{node.raw_expression!r} cannot be evaluated.",
        )
    # Parentheses are syntax-only. A grouped provider leaf may retain Qlib's
    # backend annotation, but the group must not become a separate provider
    # boundary such as ``($close)`` inside a panel-native local portion.
    if node.node_kind == "group":
        return _materialize_matrix_group(node, ctx)
    if node.numeric_backend == "qlib":
        # A provider boundary computes on the raw fields' full histories: it is
        # defined on every key it returns.
        qlib_expr = translate_to_qlib_expression(node.raw_expression)
        return _evaluate_qlib_panel_boundary(qlib_expr, ctx.qlib_run_spec, ctx)
    backend = node.numeric_backend or ""
    capability = numeric_backend_capability_for(
        backend,
        node.node_kind,
        node.operator,
        len(node.children),
    )
    if capability is None or capability.value_contract != "panel":
        raise ExpressionEvaluationBlockedError(
            "panel_backend_node_unavailable",
            f"{backend!r} has no panel handler for {node.raw_expression!r}.",
        )
    try:
        handler = _PANEL_MATERIALIZER_HANDLERS[capability.handler_key]
    except KeyError as exc:
        raise RuntimeError(
            f"No panel handler is registered for capability {capability.handler_key!r}."
        ) from exc
    ctx.child_value_frames.append({})
    try:
        result = handler(node, ctx)
    finally:
        consumed = ctx.child_value_frames.pop()
    return _bind_node_definedness(node, capability.handler_key, consumed, result, ctx)


def _bind_node_definedness(
    node: ExecutionPlanNode,
    handler_key: str,
    consumed: dict[int, PanelValue],
    result: PanelValue,
    ctx: _EvalContext,
) -> PanelValue:
    """Attach the node's definedness and clear values on its undefined keys.

    The rule comes from the executable primitive (``definedness_rule``).  The
    member rows are the keys where every panel input the handler read is
    defined; numeric arguments are defined everywhere.  Undefined inputs
    already hold NaN, so kernels drop them as window members; this step only
    makes sure no handler turned an undefined key into a value, such as a
    ``two_valued_false`` comparison writing 0 there.
    """
    rule = definedness_rule(handler_key, node.missing_semantics)
    if rule == "passthrough":
        return result
    if rule == "select":
        return _bind_select_definedness(node, consumed, result, ctx)
    inputs = [consumed[id(child)] for child in node.children if id(child) in consumed]
    domain = result.domain
    membership = ctx.universe_membership if rule == "cross_sectional" else None
    if (
        membership is None
        and result.defined_mask is None
        and all(value.domain is domain and value.defined_mask is None for value in inputs)
    ):
        return result
    member = result.defined.copy()
    for value in inputs:
        member &= _defined_on_domain(value, domain)
    if membership is not None:
        member &= membership.on_domain(domain)
    if rule == "window_any":
        defined = window_any(member, domain, _definedness_window(node))
    elif rule == "lag":
        defined = lagged(member, domain, _definedness_lag(node))
    elif rule == "lag_and_current":
        defined = member & lagged(member, domain, _definedness_lag(node))
    elif rule == "cumulative_any":
        defined = cumulative_any(member, domain)
    else:
        defined = member
    defined &= domain.observation_mask
    if np.array_equal(defined, domain.observation_mask):
        return result if result.defined_mask is None else PanelValue(domain, result.values)
    values = result.values.copy()
    values[~defined] = np.nan
    return PanelValue(domain, values, ctx.definedness_masks.intern(defined))


def _bind_select_definedness(
    node: ExecutionPlanNode,
    consumed: dict[int, PanelValue],
    result: PanelValue,
    ctx: _EvalContext,
) -> PanelValue:
    """``IF(c, t, f)``: defined where ``c`` is and the branch it selects is.

    A true condition requires only ``t`` and a false one only ``f``.  A defined
    NaN condition selects ``f`` under ``two_valued_false``; under ``propagate``
    the output is a defined NaN that requires neither branch.  A scalar branch
    is defined everywhere.
    """
    condition = consumed[id(node.children[0])]
    true_value = consumed.get(id(node.children[1]))
    false_value = consumed.get(id(node.children[2]))
    domain = result.domain
    branches = [value for value in (true_value, false_value) if value is not None]
    if result.defined_mask is None and all(
        value.domain is domain and value.defined_mask is None for value in (condition, *branches)
    ):
        return result
    condition_defined = _defined_on_domain(condition, domain)
    raw = _values_on_domain(condition, domain)
    known = condition_defined & ~np.isnan(raw)
    selects_true = known & (raw != 0.0)
    selects_false = known & (raw == 0.0)
    missing = condition_defined & np.isnan(raw)
    if ctx.run_spec.evaluation_policy.condition_missing == "two_valued_false":
        selects_false |= missing
        missing = np.zeros_like(missing)
    true_defined = _defined_on_domain(true_value, domain) if true_value is not None else True
    false_defined = _defined_on_domain(false_value, domain) if false_value is not None else True
    defined = (selects_true & true_defined) | (selects_false & false_defined) | missing
    defined &= domain.observation_mask
    if np.array_equal(defined, domain.observation_mask):
        return result if result.defined_mask is None else PanelValue(domain, result.values)
    values = result.values.copy()
    values[~defined] = np.nan
    return PanelValue(domain, values, ctx.definedness_masks.intern(defined))


def _values_on_domain(value: PanelValue, domain: PanelDomain) -> np.ndarray:
    """``value``'s values at every key of ``domain``; absent keys hold NaN."""
    if value.domain is domain:
        return value.values
    out = np.full(domain.shape, np.nan)
    rows = value.domain.instruments.get_indexer(domain.instruments)
    columns = value.domain.dates.get_indexer(domain.dates)
    keep_rows = np.flatnonzero(rows >= 0)
    keep_columns = np.flatnonzero(columns >= 0)
    if keep_rows.size and keep_columns.size:
        out[np.ix_(keep_rows, keep_columns)] = value.values[
            np.ix_(rows[keep_rows], columns[keep_columns])
        ]
    return out


def _defined_on_domain(value: PanelValue, domain: PanelDomain) -> np.ndarray:
    """``value``'s definedness at every key of ``domain``; absent keys are undefined."""
    if value.domain is domain:
        return value.defined
    out = np.zeros(domain.shape, dtype=bool)
    rows = value.domain.instruments.get_indexer(domain.instruments)
    columns = value.domain.dates.get_indexer(domain.dates)
    keep_rows = np.flatnonzero(rows >= 0)
    keep_columns = np.flatnonzero(columns >= 0)
    if keep_rows.size and keep_columns.size:
        out[np.ix_(keep_rows, keep_columns)] = value.defined[
            np.ix_(rows[keep_rows], columns[keep_columns])
        ]
    return out


def _definedness_window(node: ExecutionPlanNode) -> int:
    return _parse_window_arg(_argument_of_kind(node, "window").raw_expression)


def _definedness_lag(node: ExecutionPlanNode) -> int:
    return _parse_positive_integer_literal(
        _argument_of_kind(node, "positive_integer").raw_expression,
        label="Lag periods",
    )


def _argument_of_kind(node: ExecutionPlanNode, kind: str) -> ExecutionPlanNode:
    spec = DEFAULT_OPERATOR_REGISTRY.get(node.operator or "")
    kinds = spec.argument_kinds if spec is not None else ()
    if kind not in kinds or kinds.index(kind) >= len(node.children):
        raise RuntimeError(f"{node.operator!r} declares no {kind!r} argument for definedness.")
    return node.children[kinds.index(kind)]


def _cross_section_source(source: PanelValue, ctx: _EvalContext) -> PanelValue:
    """Restrict a cross-sectional input to the day's universe members."""
    membership = ctx.universe_membership
    if membership is None:
        return source
    keep = source.defined & membership.on_domain(source.domain)
    if np.array_equal(keep, source.defined):
        return source
    values = source.values.copy()
    values[~keep] = np.nan
    return PanelValue(source.domain, values, ctx.definedness_masks.intern(keep))


def _restrict_frame_to_universe(frame: pd.DataFrame, ctx: _EvalContext) -> pd.DataFrame:
    """Keep only universe-member rows of a whole-Qlib expression's frame."""
    membership = ctx.universe_membership
    if membership is None or frame.empty:
        return frame
    rows = membership.instruments.get_indexer(frame["instrument"].astype(str))
    columns = membership.dates.get_indexer(pd.DatetimeIndex(frame["datetime"]))
    known = (rows >= 0) & (columns >= 0)
    member = np.zeros(len(frame), dtype=bool)
    member[known] = membership.mask[rows[known], columns[known]]
    return frame.loc[member].reset_index(drop=True)


def _restrict_root_to_universe(value: PanelValue, ctx: _EvalContext) -> PanelValue:
    """Emit only universe-member keys; without a membership every key stays."""
    membership = ctx.universe_membership
    if membership is None:
        return value
    member = membership.on_domain(value.domain)
    if np.array_equal(member, value.observation_mask):
        return value
    domain = ctx.domain_interner.intern(
        PanelDomain(value.domain.dates, value.domain.instruments, member)
    )
    values = value.values.copy()
    values[~member] = np.nan
    defined = value.defined & member
    return PanelValue(domain, values, defined)


def _materialize_matrix_literal_node(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    del node, ctx
    raise ValueError("A bare numeric literal has no panel domain.")


def _materialize_matrix_group(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    return _evaluate_panel_plan_node(node.children[0], ctx)


def _materialize_matrix_binary(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    left, right = _evaluate_matrix_binary_operands(node.children[0], node.children[1], ctx)
    return panel_binary(left, right, node.operator or "")


def _materialize_matrix_comparison(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    left, right = _evaluate_matrix_binary_operands(node.children[0], node.children[1], ctx)
    return panel_comparison(
        left,
        right,
        node.operator or "",
        condition_missing=ctx.run_spec.evaluation_policy.condition_missing,
    )


def _evaluate_matrix_condition(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    value = _evaluate_panel_plan_node(node, ctx)
    if node.node_kind in {"comparison", "logical"} or (
        node.node_kind == "unary" and node.operator == "!"
    ):
        return value
    return panel_condition(
        value,
        condition_missing=ctx.run_spec.evaluation_policy.condition_missing,
    )


def _materialize_matrix_logical(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    left = _evaluate_matrix_condition(node.children[0], ctx)
    right = _evaluate_matrix_condition(node.children[1], ctx)
    left, right = _align_matrix_values(left, right, ctx)
    return panel_logical(
        left,
        right,
        node.operator or "",
        condition_missing=ctx.run_spec.evaluation_policy.condition_missing,
    )


def _evaluate_matrix_branch(
    node: ExecutionPlanNode,
    template: PanelValue,
    ctx: _EvalContext,
) -> PanelValue:
    scalar = _try_evaluate_numeric_scalar_node(node)
    if scalar is not None:
        return _matrix_literal(scalar, template)
    return _evaluate_panel_plan_node(node, ctx)


def _materialize_matrix_ternary(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    condition = _evaluate_matrix_condition(node.children[0], ctx)
    true_value = _evaluate_matrix_branch(node.children[1], condition, ctx)
    false_value = _evaluate_matrix_branch(node.children[2], condition, ctx)
    condition, true_value = _align_matrix_values(condition, true_value, ctx)
    condition, false_value = _align_matrix_values(condition, false_value, ctx)
    # The second alignment may enlarge condition with false-only keys; extend
    # the true branch to that final three-way domain before selecting.
    true_value, condition = _align_matrix_values(true_value, condition, ctx)
    return panel_select(
        condition,
        true_value,
        false_value,
        condition_missing=ctx.run_spec.evaluation_policy.condition_missing,
    )


def _materialize_matrix_unary(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    child = _evaluate_panel_plan_node(node.children[0], ctx)
    if node.operator == "!":
        return panel_not(
            child,
            condition_missing=ctx.run_spec.evaluation_policy.condition_missing,
        )
    return panel_unary(child, node.operator or "")


def _evaluate_matrix_binary_operands(
    left_node: ExecutionPlanNode,
    right_node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> tuple[PanelValue, PanelValue]:
    """Evaluate a matrix binary pair and broadcast numeric operands by domain.

    Mirrors ``_evaluate_plan_binary_operands``: an operand qualifies when the
    whole subtree reduces to a number, so ``-1`` and ``DIVIDE(0.0, 0.0)`` are
    broadcast rather than recursed into.
    """
    left_scalar = _try_evaluate_numeric_scalar_node(left_node)
    right_scalar = _try_evaluate_numeric_scalar_node(right_node)
    if left_scalar is not None and right_scalar is not None:
        raise ValueError("A frame binary expression cannot contain only numeric literals.")
    if left_scalar is not None:
        right = _evaluate_panel_plan_node(right_node, ctx)
        return _matrix_literal(left_scalar, right), right
    left = _evaluate_panel_plan_node(left_node, ctx)
    if right_scalar is not None:
        return left, _matrix_literal(right_scalar, left)
    right = _evaluate_panel_plan_node(right_node, ctx)
    return _align_matrix_values(left, right, ctx)


def _align_matrix_values(
    left: PanelValue,
    right: PanelValue,
    ctx: _EvalContext,
) -> tuple[PanelValue, PanelValue]:
    if left.domain is right.domain:
        if ctx.batch_state is not None:
            ctx.batch_state.panel_alignment_fast_path += 1
        return left, right
    started = time.perf_counter()
    aligned = align_panel_values(
        left,
        right,
        how=ctx.run_spec.evaluation_policy.panel_alignment,
        interner=ctx.domain_interner,
    )
    if ctx.batch_state is not None:
        ctx.batch_state.panel_alignment_materialized += 1
        ctx.batch_state.panel_alignment_seconds += time.perf_counter() - started
    return (
        PanelValue(aligned.domain, aligned.left_values, aligned.left_defined_mask),
        PanelValue(aligned.domain, aligned.right_values, aligned.right_defined_mask),
    )


def _matrix_literal(scalar: float, template: PanelValue) -> PanelValue:
    values = np.full(template.values.shape, np.nan, dtype=np.float64)
    values[template.observation_mask] = scalar
    return PanelValue(template.domain, values)


_CROSS_SECTIONAL_DDOF = {
    "ZSCORE_SAMPLE": 1,
    "ZSCORE_POPULATION": 0,
    "CS_STD_SAMPLE": 1,
    "CS_STD_POPULATION": 0,
}


def _materialize_matrix_cross_sectional_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    operator = node.operator or ""
    capability = frame_materializer_for(node.node_kind, operator, len(node.children))
    if capability is None:
        raise RuntimeError(f"No frame materializer capability registered for {operator!r}.")
    handler_operator = capability.handler_operator_for(operator)
    source = _cross_section_source(_evaluate_panel_plan_node(node.children[0], ctx), ctx)
    if handler_operator == "RANK":
        return matrix_cross_sectional_rank(source)
    if handler_operator == "MEAN":
        return matrix_cross_sectional_mean(source)
    if handler_operator == "MEDIAN":
        return matrix_cross_sectional_median(source)
    if handler_operator.startswith("KURT"):
        return matrix_cross_sectional_kurtosis(
            source,
            bias=handler_operator == "KURT_BIASED",
        )
    if handler_operator.startswith("ZSCORE"):
        return matrix_cross_sectional_zscore(
            source,
            ddof=_CROSS_SECTIONAL_DDOF[handler_operator],
        )
    if handler_operator.startswith("CS_STD"):
        return matrix_cross_sectional_std(
            source,
            ddof=_CROSS_SECTIONAL_DDOF[handler_operator],
        )
    if handler_operator.startswith("SKEW"):
        return matrix_cross_sectional_skew(
            source,
            bias=handler_operator == "SKEW_BIASED",
        )
    raise RuntimeError(f"Unsupported cross-sectional panel operator: {handler_operator!r}.")


def _materialize_matrix_cross_sectional_scale_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    source = _cross_section_source(_evaluate_panel_plan_node(node.children[0], ctx), ctx)
    target_sum = 1.0
    if len(node.children) == 2:
        target_sum = _parse_finite_number_arg(
            node.children[1].raw_expression,
            label="Cross-sectional target sum",
        )
    return matrix_cross_sectional_scale(source, target_sum)


def _materialize_matrix_cross_sectional_quantile_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    source = _cross_section_source(_evaluate_panel_plan_node(node.children[0], ctx), ctx)
    quantile = _parse_quantile_arg(node.children[1].raw_expression)
    return matrix_cross_sectional_quantile(source, quantile)


def _materialize_matrix_elementwise_unary_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    operator = node.operator or ""
    capability = frame_materializer_for(node.node_kind, operator, len(node.children))
    if capability is None:
        raise RuntimeError(f"No frame materializer capability registered for {operator!r}.")
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    return panel_elementwise_unary(source, capability.handler_operator_for(operator))


def _materialize_matrix_elementwise_binary_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    operator = node.operator or ""
    capability = frame_materializer_for(node.node_kind, operator, len(node.children))
    if capability is None:
        raise RuntimeError(f"No frame materializer capability registered for {operator!r}.")
    left, right = _evaluate_matrix_binary_operands(node.children[0], node.children[1], ctx)
    return panel_binary(left, right, capability.handler_operator_for(operator))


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


def _apply_rolling_missing_semantics(
    node: ExecutionPlanNode,
    sources: PanelValue | tuple[PanelValue, ...],
    result: PanelValue,
    *,
    kernel_members: str,
    kernel_output: str = "emit_reduction",
) -> PanelValue:
    """Bind one rolling kernel result to the semantics resolved during planning."""
    semantics = node.missing_semantics
    operator = node.operator or "<unknown>"
    if kernel_members != "drop_missing":
        raise RuntimeError(f"Unsupported rolling kernel member behavior: {kernel_members!r}.")
    if not isinstance(semantics, RollingDropMissingSemantics):
        raise RuntimeError(
            f"{operator}: rolling kernel drops missing members but plan declares {semantics!r}."
        )
    if semantics.clock != "factual_rows":
        raise RuntimeError(
            f"{operator}: local rolling kernel does not support clock={semantics.clock!r}."
        )
    if kernel_output not in {"emit_reduction", "require_current"}:
        raise RuntimeError(f"Unsupported rolling kernel output behavior: {kernel_output!r}.")
    if semantics.output == "emit_reduction":
        if kernel_output == "require_current":
            raise RuntimeError(
                f"{operator}: local rolling kernel cannot emit without a current value."
            )
        return result
    if semantics.output != "require_current":
        raise RuntimeError(
            f"{operator}: local rolling kernel does not support output={semantics.output!r}."
        )
    current_inputs = sources if isinstance(sources, tuple) else (sources,)
    values = result.values.copy()
    current_missing = np.logical_or.reduce([np.isnan(source.values) for source in current_inputs])
    values[current_missing] = np.nan
    return PanelValue(result.domain, values)


def _require_recursive_missing_semantics(
    node: ExecutionPlanNode,
    expected: RecursiveMissingSemantics,
) -> None:
    semantics = node.missing_semantics
    if semantics != expected:
        operator = node.operator or "<unknown>"
        raise RuntimeError(
            f"{operator}: recursive kernel supports missing semantics {expected!r}, "
            f"but plan declares {semantics!r}."
        )


def _materialize_matrix_rolling_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
    *,
    materializer: Callable[..., PanelValue],
) -> PanelValue:
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    window = _parse_window_arg(node.children[1].raw_expression)
    result = materializer(
        source, window, min_periods=ctx.run_spec.evaluation_policy.min_periods_for(window)
    )
    return _apply_rolling_missing_semantics(
        node,
        source,
        result,
        kernel_members="drop_missing",
    )


def _materialize_matrix_recursive_rolling_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
    *,
    materializer: Callable[..., PanelValue],
    supported_semantics: RecursiveMissingSemantics,
) -> PanelValue:
    _require_recursive_missing_semantics(node, supported_semantics)
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    window = _parse_window_arg(node.children[1].raw_expression)
    return materializer(
        source, window, min_periods=ctx.run_spec.evaluation_policy.min_periods_for(window)
    )


def _materialize_matrix_smoothing_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
    *,
    materializer: Callable[..., PanelValue],
    supported_semantics: RecursiveMissingSemantics,
) -> PanelValue:
    """Materialize a three-argument ``(series, window, smoothing_numerator)`` recursion."""
    _require_recursive_missing_semantics(node, supported_semantics)
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    window = _parse_window_arg(node.children[1].raw_expression)
    numerator = _parse_window_arg(node.children[2].raw_expression)
    return materializer(
        source,
        window,
        numerator,
        min_periods=ctx.run_spec.evaluation_policy.min_periods_for(window),
    )


def _materialize_pandas_rolling_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    operator = node.operator or ""
    capability = frame_materializer_for(node.node_kind, operator, len(node.children))
    if capability is None:
        raise RuntimeError(f"No frame materializer capability registered for {operator!r}.")
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    window = _parse_window_arg(node.children[1].raw_expression)
    min_periods = ctx.run_spec.evaluation_policy.min_periods_for(window)
    operation = capability.handler_operator_for(operator)
    result = pandas_rolling_unary(
        source,
        window,
        min_periods=min_periods,
        operation=operation,
    )
    if isinstance(node.missing_semantics, RecursiveMissingSemantics):
        _require_recursive_missing_semantics(
            node,
            _RECURSIVE_DECAY_EMIT_CUMULATIVE,
        )
        return result
    kernel_output = (
        "require_current"
        if operation in PANDAS_REQUIRE_CURRENT_ROLLING_IMPLEMENTATIONS
        else "emit_reduction"
    )
    return _apply_rolling_missing_semantics(
        node,
        source,
        result,
        kernel_members="drop_missing",
        kernel_output=kernel_output,
    )


def _materialize_pandas_exponential_decay_wma_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    operator = node.operator or ""
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    window = _parse_window_arg(node.children[1].raw_expression)
    min_periods = ctx.run_spec.evaluation_policy.min_periods_for(window)
    if operator == "WMA_EXP_DECAY":
        decay = _parse_decay_arg(node.children[2].raw_expression)
    elif operator == "WMA_EXP_DECAY_0P9":
        decay = 0.9
    else:
        raise ValueError(f"Unsupported exponential-decay WMA operator: {operator!r}")
    result = pandas_exponential_decay_wma(
        source,
        window,
        min_periods=min_periods,
        decay=decay,
    )
    return _apply_rolling_missing_semantics(
        node,
        source,
        result,
        kernel_members="drop_missing",
    )


def _materialize_pandas_pair_rolling_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    operator = node.operator or ""
    capability = frame_materializer_for(node.node_kind, operator, len(node.children))
    if capability is None:
        raise RuntimeError(f"No frame materializer capability registered for {operator!r}.")
    left, right = _evaluate_matrix_binary_operands(node.children[0], node.children[1], ctx)
    window = _parse_window_arg(node.children[2].raw_expression)
    result = pandas_pair_rolling(
        left,
        right,
        window,
        min_periods=ctx.run_spec.evaluation_policy.min_periods_for(window),
        operation=capability.handler_operator_for(operator),
    )
    return _apply_rolling_missing_semantics(
        node,
        (left, right),
        result,
        kernel_members="drop_missing",
    )


def _materialize_matrix_pair_regression_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    operator = node.operator or ""
    capability = frame_materializer_for(node.node_kind, operator, len(node.children))
    if capability is None:
        raise RuntimeError(f"No frame materializer capability registered for {operator!r}.")
    dependent, independent = _evaluate_matrix_binary_operands(
        node.children[0],
        node.children[1],
        ctx,
    )
    window = _parse_window_arg(node.children[2].raw_expression)
    operation = capability.handler_operator_for(operator)
    result = matrix_pair_regression(
        dependent,
        independent,
        window,
        min_periods=ctx.run_spec.evaluation_policy.min_periods_for(window),
        operation=operation,
    )
    return _apply_rolling_missing_semantics(
        node,
        (dependent, independent),
        result,
        kernel_members="drop_missing",
        kernel_output="require_current" if operation == "residual" else "emit_reduction",
    )


def _materialize_matrix_sequence_regression_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    operator = node.operator or ""
    capability = frame_materializer_for(node.node_kind, operator, len(node.children))
    if capability is None:
        raise RuntimeError(f"No frame materializer capability registered for {operator!r}.")
    dependent = _evaluate_panel_plan_node(node.children[0], ctx)
    sequence_length = _parse_positive_integer_literal(
        node.children[1].raw_expression,
        label="Sequence length",
    )
    window = _parse_window_arg(node.children[2].raw_expression)
    if sequence_length < window:
        raise ValueError(
            f"Sequence length must be >= rolling window, got {sequence_length!r} < {window!r}."
        )
    operation = capability.handler_operator_for(operator)
    result = matrix_sequence_regression(
        dependent,
        window,
        min_periods=ctx.run_spec.evaluation_policy.min_periods_for(window),
        operation=operation,
    )
    return _apply_rolling_missing_semantics(
        node,
        dependent,
        result,
        kernel_members="drop_missing",
        kernel_output="require_current" if operation == "residual" else "emit_reduction",
    )


def _materialize_matrix_time_regression_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    """Materialize Qlib's one-series rolling regression primitives locally."""
    operator = node.operator or ""
    capability = frame_materializer_for(node.node_kind, operator, len(node.children))
    if capability is None:
        raise RuntimeError(f"No frame materializer capability registered for {operator!r}.")
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    window = _parse_window_arg(node.children[1].raw_expression)
    operation = capability.handler_operator_for(operator)
    result = matrix_sequence_regression(
        source,
        window,
        min_periods=ctx.run_spec.evaluation_policy.min_periods_for(window),
        operation=operation,
    )
    return _apply_rolling_missing_semantics(
        node,
        source,
        result,
        kernel_members="drop_missing",
        kernel_output="require_current" if operation == "residual" else "emit_reduction",
    )


def _materialize_matrix_sequence_rolling_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    operator = node.operator or ""
    capability = frame_materializer_for(node.node_kind, operator, len(node.children))
    if capability is None:
        raise RuntimeError(f"No frame materializer capability registered for {operator!r}.")
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    window = _parse_window_arg(node.children[1].raw_expression)
    result = matrix_sequence_rolling(
        source,
        window,
        min_periods=ctx.run_spec.evaluation_policy.min_periods_for(window),
        operation=capability.handler_operator_for(operator),
    )
    return _apply_rolling_missing_semantics(
        node,
        source,
        result,
        kernel_members="drop_missing",
    )


def _materialize_pandas_rolling_quantile_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    window = _parse_window_arg(node.children[1].raw_expression)
    result = pandas_rolling_quantile(
        source,
        window,
        min_periods=ctx.run_spec.evaluation_policy.min_periods_for(window),
        quantile=_parse_quantile_arg(node.children[2].raw_expression),
    )
    return _apply_rolling_missing_semantics(
        node,
        source,
        result,
        kernel_members="drop_missing",
    )


def _materialize_pandas_pct_change_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    operator = node.operator or ""
    capability = frame_materializer_for(node.node_kind, operator, len(node.children))
    if capability is None:
        raise RuntimeError(f"No frame materializer capability registered for {operator!r}.")
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    periods = _parse_window_arg(node.children[1].raw_expression)
    return pandas_pct_change(
        source,
        periods,
        output_policy=capability.handler_operator_for(operator),
    )


def _materialize_matrix_rolling_zscore_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    window = _parse_window_arg(node.children[1].raw_expression)
    result = matrix_rolling_zscore(
        source, window, min_periods=ctx.run_spec.evaluation_policy.min_periods_for(window)
    )
    return _apply_rolling_missing_semantics(
        node,
        source,
        result,
        kernel_members="drop_missing",
        kernel_output="require_current",
    )


def _materialize_matrix_delay_call(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    periods = _parse_positive_integer_literal(node.children[1].raw_expression, label="Lag periods")
    return matrix_delay(source, periods)


def _materialize_matrix_delta_call(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    source = _evaluate_panel_plan_node(node.children[0], ctx)
    periods = _parse_positive_integer_literal(node.children[1].raw_expression, label="Lag periods")
    return panel_binary(source, matrix_delay(source, periods), "-")


def _materialize_external_field(node: ExecutionPlanNode, ctx: _EvalContext) -> PanelValue:
    """Place one caller-supplied field on the market observation domain."""
    supplied = ctx.external_fields.get(node.raw_expression) if ctx.external_fields else None
    if supplied is None:
        raise ExpressionEvaluationBlockedError(
            "missing_field_dependency",
            f"{node.raw_expression} is an external field (field_registry provider=external); "
            "pass its values through external_fields.",
        )
    template = _evaluate_qlib_panel_boundary(
        EXTERNAL_FIELD_TEMPLATE_EXPRESSION,
        ctx.qlib_run_spec,
        ctx,
    )
    values, coverage = supplied.values_on(
        template.domain,
        coverage_window=(ctx.run_spec.start_time, ctx.run_spec.end_time),
    )
    if ctx.batch_state is not None:
        ctx.batch_state.external_field_coverage[supplied.name] = coverage.to_dict()
    return PanelValue(template.domain, values)


def _reindex_panel_values(source: PanelValue, domain: PanelDomain) -> np.ndarray:
    """Read ``source`` at every key of ``domain``; absent keys are NaN."""
    if source.domain is domain:
        return source.values
    out = np.full(domain.shape, np.nan, dtype=np.float64)
    rows = source.domain.instruments.get_indexer(domain.instruments)
    columns = source.domain.dates.get_indexer(domain.dates)
    keep_rows = np.flatnonzero(rows >= 0)
    keep_columns = np.flatnonzero(columns >= 0)
    if keep_rows.size and keep_columns.size:
        out[np.ix_(keep_rows, keep_columns)] = source.values[
            np.ix_(rows[keep_rows], columns[keep_columns])
        ]
    out[~domain.observation_mask] = np.nan
    return out


def _materialize_matrix_industry_neutralize_call(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> PanelValue:
    """INDUSTRY_NEUTRALIZE(x, g): the group labels follow x's domain, never widen it."""
    source = _cross_section_source(_evaluate_panel_plan_node(node.children[0], ctx), ctx)
    groups = _evaluate_panel_plan_node(node.children[1], ctx)
    return matrix_cross_sectional_group_demean(
        source,
        _reindex_panel_values(groups, source.domain),
    )


def _plan_uses_external_fields(plan: ExecutionPlan) -> bool:
    return any(is_external_field(field_name) for field_name in plan.fields)


def _external_field_inputs(
    plan: ExecutionPlan,
    external_fields: ExternalFieldSet | None,
) -> dict[str, str | None]:
    """Content digest of every external field one factor read (None: not supplied)."""
    inputs: dict[str, str | None] = {}
    for field_name in plan.fields:
        if not is_external_field(field_name):
            continue
        supplied = external_fields.get(field_name) if external_fields else None
        inputs[field_name.lstrip("$")] = supplied.content_sha256 if supplied else None
    return inputs


_PANEL_MATERIALIZER_HANDLERS: dict[str, Callable[[ExecutionPlanNode, _EvalContext], PanelValue]] = {
    "literal": _materialize_matrix_literal_node,
    "group": _materialize_matrix_group,
    "binary": _materialize_matrix_binary,
    "comparison": _materialize_matrix_comparison,
    "logical": _materialize_matrix_logical,
    "ternary": _materialize_matrix_ternary,
    "unary": _materialize_matrix_unary,
    "cross_sectional": _materialize_matrix_cross_sectional_call,
    "cross_sectional_quantile": _materialize_matrix_cross_sectional_quantile_call,
    "cross_sectional_scale": _materialize_matrix_cross_sectional_scale_call,
    "external_field": _materialize_external_field,
    "industry_neutralize": _materialize_matrix_industry_neutralize_call,
    "elementwise_unary": _materialize_matrix_elementwise_unary_call,
    "elementwise_binary": _materialize_matrix_elementwise_binary_call,
    "pandas_rolling": _materialize_pandas_rolling_call,
    "pandas_exponential_decay_wma": _materialize_pandas_exponential_decay_wma_call,
    "pandas_pair_rolling": _materialize_pandas_pair_rolling_call,
    "pair_regression": _materialize_matrix_pair_regression_call,
    "sequence_regression": _materialize_matrix_sequence_regression_call,
    "time_regression": _materialize_matrix_time_regression_call,
    "sequence_rolling": _materialize_matrix_sequence_rolling_call,
    "pandas_rolling_quantile": _materialize_pandas_rolling_quantile_call,
    "pandas_pct_change": _materialize_pandas_pct_change_call,
    "wilder_rma": partial(
        _materialize_matrix_recursive_rolling_call,
        materializer=matrix_wilder_rma,
        supported_semantics=_RECURSIVE_HOLD_MASK_ROLLING,
    ),
    "smoothed_moving_average": partial(
        _materialize_matrix_smoothing_call,
        materializer=matrix_smoothed_moving_average,
        supported_semantics=_RECURSIVE_HOLD_MASK_ROLLING,
    ),
    "ewm_adjusted": partial(
        _materialize_matrix_smoothing_call,
        materializer=matrix_ewm_adjusted,
        supported_semantics=_RECURSIVE_DECAY_EMIT_CUMULATIVE,
    ),
    "linear_decay": partial(_materialize_matrix_rolling_call, materializer=matrix_linear_decay),
    "rolling_mean": partial(_materialize_matrix_rolling_call, materializer=matrix_rolling_mean),
    "rolling_sum": partial(_materialize_matrix_rolling_call, materializer=matrix_rolling_sum),
    "rolling_std": partial(_materialize_matrix_rolling_call, materializer=matrix_rolling_std),
    "rolling_var": partial(_materialize_matrix_rolling_call, materializer=matrix_rolling_var),
    "rolling_skew": partial(_materialize_matrix_rolling_call, materializer=matrix_rolling_skew),
    "rolling_skew_biased": partial(
        _materialize_matrix_rolling_call, materializer=matrix_rolling_skew_biased
    ),
    "rolling_kurt": partial(_materialize_matrix_rolling_call, materializer=matrix_rolling_kurt),
    "rolling_kurt_biased": partial(
        _materialize_matrix_rolling_call, materializer=matrix_rolling_kurt_biased
    ),
    "rolling_zscore": _materialize_matrix_rolling_zscore_call,
    "rolling_max": partial(_materialize_matrix_rolling_call, materializer=matrix_rolling_max),
    "rolling_min": partial(_materialize_matrix_rolling_call, materializer=matrix_rolling_min),
    "rolling_product": partial(
        _materialize_matrix_rolling_call,
        materializer=matrix_rolling_product,
    ),
    "rolling_argmax": partial(_materialize_matrix_rolling_call, materializer=matrix_rolling_argmax),
    "rolling_argmin": partial(_materialize_matrix_rolling_call, materializer=matrix_rolling_argmin),
    "rolling_argmax_from_start": partial(
        _materialize_matrix_rolling_call,
        materializer=matrix_rolling_argmax_from_start,
    ),
    "rolling_argmin_from_start": partial(
        _materialize_matrix_rolling_call,
        materializer=matrix_rolling_argmin_from_start,
    ),
    "delay": _materialize_matrix_delay_call,
    "delta": _materialize_matrix_delta_call,
}
_DECLARED_PANEL_HANDLER_KEYS = frozenset(
    capability.handler_key
    for capability in NUMERIC_BACKEND_CAPABILITIES
    if capability.value_contract == "panel"
)
if frozenset(_PANEL_MATERIALIZER_HANDLERS) != _DECLARED_PANEL_HANDLER_KEYS:
    raise RuntimeError(
        "Panel capability/handler registration mismatch: "
        f"declared={sorted(_DECLARED_PANEL_HANDLER_KEYS)!r}, "
        f"implemented={sorted(_PANEL_MATERIALIZER_HANDLERS)!r}."
    )


def _declared_pandas_implementations(handler_key: str) -> frozenset[str]:
    implementations: set[str] = set()
    for numeric_capability in NUMERIC_BACKEND_CAPABILITIES:
        if numeric_capability.backend != "pandas" or numeric_capability.handler_key != handler_key:
            continue
        for operator in numeric_capability.operators:
            materializer_capability = frame_materializer_for(
                numeric_capability.node_kind,
                operator,
                numeric_capability.min_args,
            )
            if materializer_capability is None:
                raise RuntimeError(
                    f"No materializer implementation mapping is declared for {operator!r}."
                )
            implementations.add(materializer_capability.handler_operator_for(operator))
    return frozenset(implementations)


_PANDAS_IMPLEMENTATION_REGISTRIES = {
    "pandas_rolling": PANDAS_ROLLING_IMPLEMENTATIONS,
    "pandas_pair_rolling": PANDAS_PAIR_ROLLING_IMPLEMENTATIONS,
}
for _handler_key, _implemented_operations in _PANDAS_IMPLEMENTATION_REGISTRIES.items():
    _declared_operations = _declared_pandas_implementations(_handler_key)
    if _declared_operations != _implemented_operations:
        raise RuntimeError(
            f"Pandas panel implementation mismatch for {_handler_key!r}: "
            f"declared={sorted(_declared_operations)!r}, "
            f"implemented={sorted(_implemented_operations)!r}."
        )


def _evaluate_qlib_boundary(
    expression: str,
    provider_run_spec: FactorRunSpec,
    ctx: _EvalContext,
) -> pd.DataFrame:
    """Materialize a legacy frame consumer from the canonical provider value."""
    if ctx.batch_state is None:
        return _normalize_boundary_value_frame(ctx.qlib_evaluator(expression, provider_run_spec))
    value = _evaluate_qlib_panel_boundary(expression, provider_run_spec, ctx)
    started = time.perf_counter()
    frame = value.to_long(value_name="value")
    ctx.batch_state.boundary_panel_to_long_seconds += time.perf_counter() - started
    return frame


def _evaluate_qlib_panel_boundary(
    expression: str,
    provider_run_spec: FactorRunSpec,
    ctx: _EvalContext,
) -> PanelValue:
    """Evaluate one Qlib boundary directly into the keyed value contract."""
    state = ctx.batch_state
    if state is None:
        if ctx.production_provider:
            return _evaluate_qlib_panel_values_untracked(
                [expression],
                provider_run_spec,
                ctx.domain_interner,
            )[expression]
        frame = ctx.qlib_evaluator(expression, provider_run_spec)
        return panel_value_from_long(frame, interner=ctx.domain_interner)
    request = provider_boundary_request(
        expression,
        provider_run_spec,
        source_profile_name=ctx.source_profile_name,
        source_profile_version=ctx.source_profile_version,
        source_profile_fingerprint=ctx.source_profile_fingerprint,
    )
    key = _provider_request_key(request)
    cached = state.provider_values.get(key)
    if cached is not None:
        _record_provider_cache_access(state, key)
        return cached
    error = state.provider_errors.get(key)
    if error is not None:
        raise error
    state.provider_physical_calls += 1
    state.provider_single_field_calls += 1
    started = time.perf_counter()
    if ctx.production_provider:
        try:
            value = _evaluate_qlib_panel_values([expression], provider_run_spec, state)[expression]
        finally:
            state.provider_query_seconds += time.perf_counter() - started
        _cache_provider_value(state, key, value)
        state.provider_cache_misses += 1
        state.provider_response_bytes += int(value.values.nbytes)
        return value
    try:
        frame = ctx.qlib_evaluator(expression, provider_run_spec)
    finally:
        state.provider_query_seconds += time.perf_counter() - started
    value = _panel_value_from_provider_frame(frame, state)
    _cache_provider_value(state, key, value)
    state.provider_cache_misses += 1
    state.provider_response_bytes += int(frame.memory_usage(index=True, deep=True).sum())
    return value


def _record_provider_cache_access(
    state: _BatchEvaluationState,
    key: _ProviderRequestKey,
) -> None:
    if key in state.provider_prefetched_requests and key not in state.provider_consumed_requests:
        state.provider_consumed_requests.add(key)
        state.provider_cache_misses += 1
    else:
        state.provider_cache_hits += 1


def _panel_value_from_provider_frame(
    frame: pd.DataFrame,
    state: _BatchEvaluationState,
) -> PanelValue:
    started = time.perf_counter()
    before = len(state.domain_interner)
    value = panel_value_from_long(frame, interner=state.domain_interner)
    _record_provider_domain_build(state, value.domain, before, time.perf_counter() - started)
    return value


def _record_provider_domain_build(
    state: _BatchEvaluationState,
    domain: PanelDomain,
    interner_size_before: int,
    elapsed: float,
) -> None:
    state.provider_domain_builds += 1
    state.provider_domain_build_seconds += elapsed
    state.boundary_long_to_panel_seconds += elapsed
    if len(state.domain_interner) == interner_size_before:
        state.provider_domain_cache_hits += 1
        return
    state.provider_domain_cache_misses += 1
    resident_bytes = _panel_domain_resident_bytes(domain)
    state.provider_domain_resident_bytes += resident_bytes
    state.provider_domain_peak_resident_bytes = max(
        state.provider_domain_peak_resident_bytes,
        state.provider_domain_resident_bytes,
    )


def _panel_domain_resident_bytes(domain: PanelDomain) -> int:
    layout = domain.observed_history_layout
    return int(
        domain.dates.asi8.nbytes
        + domain.instruments.nbytes
        + domain.observation_mask.nbytes
        + domain.long_rows.nbytes
        + domain.long_columns.nbytes
        + sum(positions.nbytes for positions in domain.observed_positions)
        + layout.lengths.nbytes
        + (layout.packed_positions.nbytes if layout.packed_positions is not None else 0)
        + (layout.packed_mask.nbytes if layout.packed_mask is not None else 0)
    )


def _cache_provider_value(
    state: _BatchEvaluationState,
    key: _ProviderRequestKey,
    value: PanelValue,
) -> None:
    if key not in state.provider_values:
        state.provider_value_resident_bytes += int(value.values.nbytes)
        state.provider_value_peak_resident_bytes = max(
            state.provider_value_peak_resident_bytes,
            state.provider_value_resident_bytes,
        )
    state.provider_values[key] = value


def _provider_request_key(request: ProviderBoundaryRequest) -> _ProviderRequestKey:
    return _ProviderRequestKey(
        expression=request.expression,
        scope_key=request.scope_key,
    )


def _collect_batch_provider_requests(
    prepared_factors: list[_PreparedFactorEvaluation | _FactorPreparationFailure],
    run_spec: FactorRunSpec,
    execution_graph: _BatchExecutionGraph,
    state: _BatchEvaluationState,
) -> list[ProviderBoundaryRequest]:
    """Collect maximal Qlib boundaries from the already-built union graph."""

    requests: list[ProviderBoundaryRequest] = []
    for candidate_key in execution_graph.topological_order:
        graph_node = execution_graph.nodes[candidate_key]
        node = graph_node.node
        is_provider_boundary = node.numeric_backend == "qlib"
        if not is_provider_boundary:
            continue
        provider_run_spec = _resolved_provider_run_spec(
            run_spec,
            graph_node.required_history_lookback,
            use_provider_calendar=True,
            batch_state=state,
        )
        requests.append(
            provider_boundary_request(
                translate_to_qlib_expression(node.raw_expression),
                provider_run_spec,
                source_profile_name=graph_node.source_profile_name,
                source_profile_version=graph_node.source_profile_version,
                source_profile_fingerprint=graph_node.source_profile_fingerprint,
            )
        )

    # Raw Qlib-language roots are intentionally absent from the local union
    # graph, but distinct roots under the same run scope are still fusible.
    for prepared in prepared_factors:
        if isinstance(prepared, _FactorPreparationFailure):
            continue
        resolved_plan = prepared.resolved_plan
        if (
            prepared.resolution_error is not None
            or resolved_plan is None
            or prepared.execution_plan.evaluation_status != "ready"
            or resolved_plan.runtime_status != "ready"
            or resolved_plan.numeric_backend_status != "ready"
            or prepared.execution_plan.expression_language != "qlib"
        ):
            continue
        expression = str(
            prepared.execution_plan.normalized_expression or prepared.execution_plan.raw_expression
        ).strip()
        provider_run_spec = _resolved_provider_run_spec(
            run_spec,
            resolved_plan.required_history_lookback(),
            use_provider_calendar=True,
            batch_state=state,
        )
        requests.append(
            provider_boundary_request(
                expression,
                provider_run_spec,
                source_profile_name=prepared.execution_plan.source_profile,
                source_profile_version=prepared.execution_plan.source_profile_version,
                source_profile_fingerprint=(prepared.execution_plan.source_profile_fingerprint),
            )
        )
    return requests


def _prefetch_provider_requests(
    requests: list[ProviderBoundaryRequest],
    state: _BatchEvaluationState,
) -> None:
    groups = group_provider_requests(requests)
    state.provider_scope_groups = len(groups)
    state.provider_expressions_requested = sum(len(group.expressions) for group in groups)
    for group in groups:
        if len(group.expressions) > 1:
            _prefetch_provider_group(group, state, split_retry=False)


def _prefetch_provider_group(
    group: ProviderFetchGroup,
    state: _BatchEvaluationState,
    *,
    split_retry: bool,
) -> None:
    expressions = list(group.expressions)
    if split_retry:
        state.provider_split_retry_calls += 1
    state.provider_physical_calls += 1
    if len(expressions) > 1:
        state.provider_multi_field_calls += 1
    else:
        state.provider_single_field_calls += 1
        if split_retry:
            state.provider_single_fallback_calls += 1

    started = time.perf_counter()
    try:
        values = _evaluate_qlib_panel_values(expressions, group.run_spec, state)
        if set(values) != set(expressions):
            raise ValueError(
                "Qlib batch evaluator returned an unexpected expression set: "
                f"requested={expressions!r}, returned={sorted(values)!r}."
            )
    except Exception as exc:
        state.provider_query_seconds += time.perf_counter() - started
        if len(expressions) == 1:
            request = ProviderBoundaryRequest(
                expression=expressions[0],
                run_spec=group.run_spec,
                scope_key=group.scope_key,
            )
            state.provider_errors[_provider_request_key(request)] = exc
            return
        midpoint = len(expressions) // 2
        for subset in (expressions[:midpoint], expressions[midpoint:]):
            _prefetch_provider_group(
                ProviderFetchGroup(
                    scope_key=group.scope_key,
                    run_spec=group.run_spec,
                    expressions=tuple(subset),
                ),
                state,
                split_retry=True,
            )
        return

    state.provider_query_seconds += time.perf_counter() - started
    if len(expressions) > 1:
        state.provider_expressions_fused += len(expressions)
    for expression in expressions:
        request = ProviderBoundaryRequest(
            expression=expression,
            run_spec=group.run_spec,
            scope_key=group.scope_key,
        )
        key = _provider_request_key(request)
        value = values[expression]
        _cache_provider_value(state, key, value)
        state.provider_prefetched_requests.add(key)
        state.provider_response_bytes += int(value.values.nbytes)


def _build_batch_execution_graph(
    prepared_factors: list[_PreparedFactorEvaluation | _FactorPreparationFailure],
    run_spec: FactorRunSpec,
) -> _BatchExecutionGraph:
    """Build one scoped union DAG without changing per-factor error handling."""
    nodes: dict[_BatchNodeCandidateKey, _BatchExecutionGraphNode] = {}
    topological_order: list[_BatchNodeCandidateKey] = []
    roots: list[_BatchNodeCandidateKey] = []
    run_spec_json = json.dumps(run_spec.to_dict(), sort_keys=True, separators=(",", ":"))

    def add_node(
        node: ExecutionPlanNode,
        *,
        required_history_lookback: int,
        profile_name: str | None,
        profile_version: str | None,
        profile_fingerprint: str | None,
    ) -> _BatchNodeCandidateKey | None:
        while node.node_kind == "group" and len(node.children) == 1:
            node = node.children[0]
        # A numeric-only subtree is never scheduled on its own.  It has no panel
        # domain of its own -- it takes one from the operand beside it -- so
        # hoisting it into the graph would evaluate it with no sibling in reach.
        # Testing only `node_kind == "literal"` missed `-1`, which is a unary
        # node over a literal, and `DIVIDE(0.0, 0.0)`, which lowers to a binary
        # over two literals.
        if _try_evaluate_numeric_scalar_node(node) is not None:
            return None
        if node.numeric_backend not in {"numpy", "pandas", "qlib"}:
            return None
        is_local = node.numeric_backend in {"numpy", "pandas"}

        key = _BatchNodeCandidateKey(
            node_signature=_execution_node_signature(node),
            run_spec_json=run_spec_json,
            required_history_lookback=required_history_lookback,
            source_profile_name=profile_name,
            source_profile_version=profile_version,
            source_profile_fingerprint=profile_fingerprint,
        )
        if key in nodes:
            return key

        dependencies: list[_BatchNodeCandidateKey] = []
        # A Qlib node is already a maximal provider boundary.  Its parsed
        # descendants are translated and fetched as one expression, not
        # materialized independently by the local executor.
        if is_local:
            for child in node.children:
                dependency = add_node(
                    child,
                    required_history_lookback=required_history_lookback,
                    profile_name=profile_name,
                    profile_version=profile_version,
                    profile_fingerprint=profile_fingerprint,
                )
                if dependency is not None:
                    dependencies.append(dependency)
        nodes[key] = _BatchExecutionGraphNode(
            key=key,
            node=node,
            dependencies=tuple(dependencies),
            required_history_lookback=required_history_lookback,
            source_profile_name=profile_name,
            source_profile_version=profile_version,
            source_profile_fingerprint=profile_fingerprint,
        )
        topological_order.append(key)
        return key

    for prepared in prepared_factors:
        if isinstance(prepared, _FactorPreparationFailure):
            continue
        plan = prepared.execution_plan
        resolved = prepared.resolved_plan
        if (
            plan.evaluation_status != "ready"
            or prepared.resolution_error is not None
            or resolved is None
            or resolved.runtime_status != "ready"
            or resolved.numeric_backend_status != "ready"
            or resolved.expression_language == "qlib"
        ):
            continue

        lookback = resolved.required_history_lookback()
        root = add_node(
            resolved.root,
            required_history_lookback=lookback,
            profile_name=plan.source_profile,
            profile_version=plan.source_profile_version,
            profile_fingerprint=plan.source_profile_fingerprint,
        )
        if root is not None:
            roots.append(root)

    consumer_counts: Counter[_BatchNodeCandidateKey] = Counter(roots)
    for graph_node in nodes.values():
        consumer_counts.update(graph_node.dependencies)
    shared_local_nodes = {
        key
        for key, count in consumer_counts.items()
        if count > 1 and nodes[key].node.numeric_backend in {"numpy", "pandas"}
    }
    return _BatchExecutionGraph(
        nodes=nodes,
        topological_order=tuple(topological_order),
        roots=tuple(roots),
        consumer_counts=consumer_counts,
        shared_local_nodes=shared_local_nodes,
    )


def _batch_node_candidate_key(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> _BatchNodeCandidateKey:
    return _BatchNodeCandidateKey(
        node_signature=_execution_node_signature(node),
        run_spec_json=ctx.batch_run_spec_json,
        required_history_lookback=ctx.required_history_lookback,
        source_profile_name=ctx.source_profile_name,
        source_profile_version=ctx.source_profile_version,
        source_profile_fingerprint=ctx.source_profile_fingerprint,
    )


def _batch_node_request_key(
    node: ExecutionPlanNode,
    ctx: _EvalContext,
) -> _BatchNodeRequestKey:
    return _BatchNodeRequestKey(
        node_signature=_execution_node_signature(node),
        run_spec_json=ctx.batch_run_spec_json,
        required_history_lookback=ctx.required_history_lookback,
        provider_run_spec_json=ctx.batch_provider_run_spec_json,
        source_profile_name=ctx.source_profile_name,
        source_profile_version=ctx.source_profile_version,
        source_profile_fingerprint=ctx.source_profile_fingerprint,
    )


def _execution_missing_semantics_contract(node: ExecutionPlanNode) -> dict[str, Any]:
    """Serialize the resolved missing-value contract owned by one execution tree."""
    return {
        "operator": node.operator,
        "missing_semantics": (
            node.missing_semantics.to_dict() if node.missing_semantics is not None else None
        ),
        "delegated_missing_semantics": (
            node.delegated_missing_semantics.to_dict()
            if node.delegated_missing_semantics is not None
            else None
        ),
        "children": [_execution_missing_semantics_contract(child) for child in node.children],
    }


def _execution_node_signature(node: ExecutionPlanNode) -> tuple[Any, ...]:
    """Return a source-span-independent identity for one resolved AST node."""
    if node.node_kind == "group" and len(node.children) == 1:
        return _execution_node_signature(node.children[0])
    children = tuple(_execution_node_signature(child) for child in node.children)
    leaf_value = node.raw_expression.strip() if not children else None
    missing_semantics = (
        json.dumps(node.missing_semantics.to_dict(), sort_keys=True, separators=(",", ":"))
        if node.missing_semantics is not None
        else None
    )
    delegated_missing_semantics = (
        json.dumps(
            node.delegated_missing_semantics.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
        )
        if node.delegated_missing_semantics is not None
        else None
    )
    return (
        node.node_kind,
        node.operator,
        node.runtime_route,
        node.numeric_backend,
        missing_semantics,
        delegated_missing_semantics,
        leaf_value,
        children,
    )


def _evaluate_qlib_expression(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
    return _evaluate_qlib_expressions([expression], run_spec)[expression]


_DEFAULT_QLIB_EXPRESSION_EVALUATOR = _evaluate_qlib_expression


def _evaluate_qlib_expressions(
    expressions: list[str],
    run_spec: FactorRunSpec,
) -> dict[str, pd.DataFrame]:
    """Evaluate exact Qlib expressions in one physical multi-field request."""
    requested, field_df, columns_by_expression = _load_qlib_expression_frame(
        expressions,
        run_spec,
    )

    values: dict[str, pd.DataFrame] = {}
    for expression, value_column in columns_by_expression.items():
        out = field_df[["datetime", "instrument", value_column]].rename(
            columns={value_column: "value"}
        )
        out["value"] = pd.to_numeric(out["value"], errors="coerce")
        values[expression] = _normalize_boundary_value_frame(out)
    return values


def _evaluate_qlib_panel_values(
    expressions: list[str],
    run_spec: FactorRunSpec,
    state: _BatchEvaluationState,
) -> dict[str, PanelValue]:
    """Scatter one physical provider response into shared-domain values."""
    requested, field_df, columns_by_expression = _load_qlib_expression_frame(
        expressions,
        run_spec,
        state=state,
    )
    started = time.perf_counter()
    before = len(state.domain_interner)
    values = _panel_values_from_provider_response(
        requested,
        field_df,
        columns_by_expression,
        state.domain_interner,
    )
    domain = next(iter(values.values())).domain
    _record_provider_domain_build(state, domain, before, time.perf_counter() - started)
    return values


def _evaluate_qlib_panel_values_untracked(
    expressions: list[str],
    run_spec: FactorRunSpec,
    interner: PanelDomainInterner,
) -> dict[str, PanelValue]:
    requested, field_df, columns_by_expression = _load_qlib_expression_frame(
        expressions,
        run_spec,
    )
    return _panel_values_from_provider_response(
        requested,
        field_df,
        columns_by_expression,
        interner,
    )


def _panel_values_from_provider_response(
    requested: list[str],
    field_df: pd.DataFrame,
    columns_by_expression: dict[str, str],
    interner: PanelDomainInterner,
) -> dict[str, PanelValue]:
    value_columns = [columns_by_expression[expression] for expression in requested]
    by_column = panel_values_from_long(
        field_df,
        value_columns=value_columns,
        interner=interner,
    )
    return {expression: by_column[columns_by_expression[expression]] for expression in requested}


def _provider_universe(
    run_spec: FactorRunSpec,
    state: _BatchEvaluationState | None = None,
) -> tuple[QlibMarketUniverse, UniverseMembership | None]:
    """The market's members over the provider range, and their daily membership.

    Resolved once per provider scope: every instrument that was a member at any
    time between the provider start and the run end.  Their full histories are
    read, so time-series nodes see an instrument's rows from before it joined;
    the membership then confines cross-sections and the output to members.
    """
    key = (
        run_spec.provider_uri,
        run_spec.region,
        run_spec.market,
        str(run_spec.start_time),
        str(run_spec.end_time),
        run_spec.freq,
    )
    cached = state.provider_universes.get(key) if state is not None else None
    if cached is not None:
        return cached
    universe = load_qlib_universe(
        provider_uri=run_spec.provider_uri,
        region=run_spec.region,
        market=run_spec.market,
        start_time=str(run_spec.start_time),
        end_time=str(run_spec.end_time),
        freq=run_spec.freq,
    )
    resolved = (universe, UniverseMembership.from_spans(universe.calendar, universe.spans))
    if state is not None:
        state.provider_universes[key] = resolved
    return resolved


def _load_qlib_expression_frame(
    expressions: list[str],
    run_spec: FactorRunSpec,
    *,
    state: _BatchEvaluationState | None = None,
) -> tuple[list[str], pd.DataFrame, dict[str, str]]:
    """Load one provider frame and resolve every requested expression column.

    The provider reads the full histories of the market's members over the
    provider range, never histories cropped to membership spans.
    """
    requested = list(dict.fromkeys(str(expression).strip() for expression in expressions))
    if not requested or any(not expression for expression in requested):
        raise ValueError("expressions must contain at least one non-empty Qlib expression.")
    universe, _ = _provider_universe(run_spec, state)
    field_df = load_qlib_features(
        provider_uri=run_spec.provider_uri,
        region=run_spec.region,
        market=run_spec.market,
        fields=requested,
        start_time=run_spec.start_time,
        end_time=run_spec.end_time,
        freq=run_spec.freq,
        instruments=universe.instruments,
    )
    value_columns = [
        str(column) for column in field_df.columns if column not in {"datetime", "instrument"}
    ]
    duplicated = sorted({column for column in value_columns if value_columns.count(column) > 1})
    if duplicated:
        raise ValueError(f"Qlib returned duplicate expression columns: {duplicated!r}")
    if len(requested) == 1:
        columns_by_expression = {
            requested[0]: _resolve_value_column(field_df, requested[0]),
        }
    else:
        missing = [expression for expression in requested if expression not in value_columns]
        if missing:
            raise ValueError(
                "Qlib multi-field response cannot be mapped exactly; "
                f"missing columns for expressions: {missing!r}; returned={value_columns!r}."
            )
        columns_by_expression = {expression: expression for expression in requested}
    return requested, field_df, columns_by_expression


def _resolve_provider_run_spec(
    run_spec: FactorRunSpec,
    required_history_lookback: int,
    *,
    provider_history_start_time: str | None = None,
) -> FactorRunSpec:
    """Resolve the exact provider scope used by both unary and batch paths."""

    if run_spec.history_policy == "instrument_observation_continuity":
        return replace(run_spec, start_time=str(run_spec.history_start_time))
    if not required_history_lookback:
        return run_spec
    # Injected evaluators have no provider-calendar API, so retain the
    # conservative calendar buffer used by the existing unary path.
    start = (
        pd.Timestamp(provider_history_start_time)
        if provider_history_start_time is not None
        else pd.Timestamp(run_spec.start_time)
        - pd.Timedelta(days=math.ceil(required_history_lookback * 8 / 5) + 15)
    )
    return replace(run_spec, start_time=str(start.date()))


def _resolved_provider_run_spec(
    run_spec: FactorRunSpec,
    required_history_lookback: int,
    *,
    use_provider_calendar: bool,
    batch_state: _BatchEvaluationState | None,
) -> FactorRunSpec:
    provider_start: str | None = None
    if (
        use_provider_calendar
        and required_history_lookback
        and run_spec.history_policy != "instrument_observation_continuity"
    ):
        if batch_state is not None:
            provider_start = batch_state.provider_history_start_times.get(required_history_lookback)
        if provider_start is None:
            provider_start = _provider_history_start_time(
                run_spec,
                required_history_lookback,
            )
            if batch_state is not None:
                batch_state.provider_history_start_times[required_history_lookback] = provider_start
    return _resolve_provider_run_spec(
        run_spec,
        required_history_lookback,
        provider_history_start_time=provider_start,
    )


def provider_history_start_time(run_spec: FactorRunSpec, required_history_lookback: int) -> str:
    """Earliest date the provider boundary reads for a plan with this lookback.

    Callers that supply ``external_fields`` use it to cover the same window as
    the Qlib ``$close`` template the evaluator places them on.
    """
    return _resolved_provider_run_spec(
        run_spec,
        int(required_history_lookback),
        use_provider_calendar=True,
        batch_state=None,
    ).start_time


def _provider_history_start_time(run_spec: FactorRunSpec, lookback: int) -> str:
    """Resolve a prior start date from the configured provider's trading calendar.

    This is intentionally performed at the Qlib boundary instead of assuming
    weekday arithmetic: Chinese exchange holidays would otherwise make a
    nominal five-day warm-up contain fewer than five observations.  Injected
    evaluators used by callers/tests do not need Qlib initialization and keep
    the deterministic weekday fallback in ``_EvalContext``.
    """
    init_qlib(provider_uri=run_spec.provider_uri, region=run_spec.region)
    from qlib.data import D

    try:
        calendar = D.calendar(end_time=run_spec.start_time, freq=run_spec.freq)
    except TypeError:
        calendar = D.calendar(None, run_spec.start_time, run_spec.freq)
    dates = pd.DatetimeIndex(pd.to_datetime(calendar))
    before_start = dates[dates < pd.Timestamp(run_spec.start_time)]
    if not len(before_start):
        # This is an intentional provider-calendar clamp, not an unavailable
        # calendar lookup.  Keeping the public start avoids falling through to
        # the injected-evaluator fallback and requesting before the dataset.
        return str(pd.Timestamp(run_spec.start_time).date())
    if len(before_start) < lookback:
        return str(before_start[0].date())
    return str(before_start[-lookback].date())


def _read_expression_cache(
    expression: str,
    run_spec: FactorRunSpec,
    cache_dir: str | Path,
    *,
    expression_language: str,
    source_profile: str | None,
    source_profile_version: str | None,
    source_profile_fingerprint: str | None,
    missing_semantics_contract: dict[str, Any] | None = None,
) -> pd.DataFrame | None:
    path = _expression_cache_path(
        expression,
        run_spec,
        cache_dir,
        expression_language=expression_language,
        missing_semantics_contract=missing_semantics_contract,
    )
    if not path.is_file():
        return None
    cached = _normalize_boundary_value_frame(pd.read_parquet(path))
    _append_cache_source_profile(
        path,
        source_profile=source_profile,
        source_profile_version=source_profile_version,
        source_profile_fingerprint=source_profile_fingerprint,
    )
    return cached


def _write_expression_cache(
    value_df: pd.DataFrame,
    expression: str,
    run_spec: FactorRunSpec,
    cache_dir: str | Path,
    *,
    expression_language: str,
    source_profile: str | None,
    source_profile_version: str | None,
    source_profile_fingerprint: str | None,
    missing_semantics_contract: dict[str, Any] | None = None,
) -> None:
    """Persist the canonical frame produced by the execution boundary."""
    path = _expression_cache_path(
        expression,
        run_spec,
        cache_dir,
        expression_language=expression_language,
        missing_semantics_contract=missing_semantics_contract,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    value_df.to_parquet(path, index=False)
    source_profile_entry = _cache_source_profile_entry(
        source_profile=source_profile,
        source_profile_version=source_profile_version,
        source_profile_fingerprint=source_profile_fingerprint,
    )
    manifest = {
        "cache_key": path.stem,
        "expression": str(expression).strip(),
        "expression_language": expression_language,
        "missing_semantics_contract": missing_semantics_contract,
        "source_profiles": [source_profile_entry] if source_profile_entry is not None else [],
        "run_spec": run_spec.to_dict(),
        "engine_version": _FACTOR_EVALUATOR_CACHE_VERSION,
        "path": str(path),
    }
    _write_json_atomic(path.with_suffix(".json"), manifest)


def _expression_cache_path(
    expression: str,
    run_spec: FactorRunSpec,
    cache_dir: str | Path,
    *,
    expression_language: str,
    missing_semantics_contract: dict[str, Any] | None = None,
) -> Path:
    cache_key = _expression_cache_key(
        expression,
        run_spec,
        expression_language=expression_language,
        missing_semantics_contract=missing_semantics_contract,
    )
    return Path(cache_dir) / f"{cache_key}.parquet"


def _expression_cache_key(
    expression: str,
    run_spec: FactorRunSpec,
    *,
    expression_language: str = "canonical",
    missing_semantics_contract: dict[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "expression": str(expression).strip(),
        "expression_language": expression_language,
        "missing_semantics_contract": missing_semantics_contract,
        "run_spec": run_spec.to_dict(),
        "engine_version": _FACTOR_EVALUATOR_CACHE_VERSION,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _cache_source_profile_entry(
    *,
    source_profile: str | None,
    source_profile_version: str | None,
    source_profile_fingerprint: str | None,
) -> dict[str, str] | None:
    """Return one complete profile provenance entry, when a profile was selected."""
    values = (source_profile, source_profile_version, source_profile_fingerprint)
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("source profile cache provenance must be complete when present.")
    return {
        "name": source_profile,
        "version": source_profile_version,
        "fingerprint": source_profile_fingerprint,
    }


def _append_cache_source_profile(
    path: Path,
    *,
    source_profile: str | None,
    source_profile_version: str | None,
    source_profile_fingerprint: str | None,
) -> None:
    """Record an explicit profile that reuses an existing value cache.

    Profile provenance deliberately does not take part in the cache identity:
    by this point its rewrite has already been incorporated into ``expression``.
    The manifest is therefore an append-only audit record for compatible
    sources, rather than a record of the most recent writer.

    Recording runs on the read path, after the cached value is already in hand.
    It is therefore best-effort: a read-only cache directory, a manifest left
    unreadable by another writer, or a concurrent append must not turn a
    successful cache hit into an evaluation failure.  An incomplete provenance
    argument still raises, because that is a caller defect rather than a
    property of the cache directory.
    """
    entry = _cache_source_profile_entry(
        source_profile=source_profile,
        source_profile_version=source_profile_version,
        source_profile_fingerprint=source_profile_fingerprint,
    )
    if entry is None:
        return
    manifest_path = path.with_suffix(".json")
    try:
        _merge_cache_source_profile(manifest_path, entry)
    except Exception as exc:  # Audit provenance never gates a cached value.
        warnings.warn(
            f"Could not record source profile provenance in {manifest_path}: "
            f"{type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )


def _merge_cache_source_profile(manifest_path: Path, entry: dict[str, str]) -> None:
    """Append one deduplicated provenance entry to an existing cache manifest."""
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing = manifest.get("source_profiles", [])
    if not isinstance(existing, list):
        raise ValueError("expression cache manifest source_profiles must be a list.")
    if entry in existing:
        return
    manifest["source_profiles"] = [*existing, entry]
    _write_json_atomic(manifest_path, manifest)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write one JSON document so a reader never observes a partial file.

    The cache directory is shared, so a manifest truncated by an interrupted
    write would break every later reader.  Rendering into a sibling temporary
    file and renaming keeps the visible manifest whole at all times.
    """
    encoded = json.dumps(payload, ensure_ascii=False, indent=2)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(encoded)
        temporary_path = Path(handle.name)
    try:
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _normalize_boundary_value_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize external, cache, or compatibility API frames at their boundary."""
    required = {"datetime", "instrument", "value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Factor value frame missing columns: {sorted(missing)}")
    out = df[["datetime", "instrument", "value"]].copy()
    out["datetime"] = pd.to_datetime(out["datetime"])
    out["instrument"] = out["instrument"].astype(str).str.strip()
    # Qlib commonly exposes raw field values as float32.  Every expression
    # value enters the frame materializers through this boundary, so normalize
    # once to fp64 rather than letting the intermediate precision depend on
    # which operators happen to occur downstream (for example rolling pandas
    # operations promote while DELAY/DELTA do not).  This matches the observed
    # panel matrix runtime and the fp64 accumulator contract.
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype(np.float64)
    return out.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _parse_positive_integer_literal(token: str, *, label: str) -> int:
    """Parse a positive integer literal used by a canonical operator argument."""
    raw = token.strip()
    if not re.fullmatch(r"\d+(?:\.0+)?", raw):
        raise ValueError(f"{label} must be a positive integer literal, got {token!r}.")
    value = int(float(raw))
    if value <= 0:
        raise ValueError(f"{label} must be positive, got {token!r}.")
    return value


def _parse_window_arg(token: str) -> int:
    return _parse_positive_integer_literal(token, label="Rolling window")


def _parse_finite_number_arg(token: str, *, label: str) -> float:
    raw = token.strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{label} must be a numeric literal, got {token!r}.") from exc
    if not np.isfinite(value):
        raise ValueError(f"{label} must be finite, got {token!r}.")
    return value


def _parse_quantile_arg(token: str) -> float:
    """Parse a canonical rolling quantile in the closed unit interval."""
    raw = token.strip()
    try:
        quantile = float(raw)
    except ValueError as exc:
        raise ValueError(f"Quantile must be a numeric literal, got {token!r}.") from exc
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"Quantile must be in [0, 1], got {token!r}.")
    return quantile


def _parse_decay_arg(token: str) -> float:
    """Parse an explicit exponential-weight decay coefficient in ``(0, 1]``."""
    raw = token.strip()
    try:
        decay = float(raw)
    except ValueError as exc:
        raise ValueError(f"Decay must be a numeric literal, got {token!r}.") from exc
    if not np.isfinite(decay) or not 0.0 < decay <= 1.0:
        raise ValueError(f"Decay must be in (0, 1], got {token!r}.")
    return decay


def _resolve_value_column(df: pd.DataFrame, expression: str) -> str:
    candidates = [col for col in df.columns if col not in {"datetime", "instrument"}]
    if not candidates:
        raise ValueError(f"No value column found for expression {expression!r}.")
    if len(candidates) == 1:
        return str(candidates[0])
    normalized = expression.replace("$", "").replace(" ", "").lower()
    for col in candidates:
        if normalized in str(col).replace("$", "").replace(" ", "").lower():
            return str(col)
    return str(candidates[0])


def _apply_evaluation_policy(
    value_df: pd.DataFrame,
    run_spec: FactorRunSpec,
) -> pd.DataFrame:
    """Apply output-level semantics once after either backend has evaluated."""
    out = _normalize_boundary_value_frame(value_df)
    out = out.loc[
        (out["datetime"] >= pd.Timestamp(run_spec.start_time))
        & (out["datetime"] <= pd.Timestamp(run_spec.end_time))
    ].copy()
    policy = run_spec.evaluation_policy
    if policy.non_finite_output == "coerce_to_nan":
        out["value"] = out["value"].replace([np.inf, -np.inf], np.nan)
    elif policy.non_finite_output != "preserve":
        raise ValueError(
            "non_finite_output must be 'coerce_to_nan' or 'preserve', "
            f"got {policy.non_finite_output!r}."
        )
    return out


def _apply_panel_evaluation_policy(
    value: PanelValue,
    run_spec: FactorRunSpec,
    *,
    ctx: _EvalContext,
) -> PanelValue:
    """Apply output policy while the NumPy root still has keyed panel form."""
    out = _crop_panel_value_for_run(value, run_spec, ctx)
    policy = run_spec.evaluation_policy
    if policy.non_finite_output == "preserve":
        return out
    if policy.non_finite_output != "coerce_to_nan":
        raise ValueError(
            "non_finite_output must be 'coerce_to_nan' or 'preserve', "
            f"got {policy.non_finite_output!r}."
        )
    observed = out.values[out.observation_mask]
    if not np.isinf(observed).any():
        return out
    values = out.values.copy()
    values[np.isinf(values)] = np.nan
    return PanelValue(out.domain, values, out.defined_mask)


def _crop_panel_value_for_run(
    value: PanelValue,
    run_spec: FactorRunSpec,
    ctx: _EvalContext,
) -> PanelValue:
    dates = value.domain.dates
    start_idx = int(dates.searchsorted(pd.Timestamp(run_spec.start_time), side="left"))
    stop_idx = int(dates.searchsorted(pd.Timestamp(run_spec.end_time), side="right"))
    if start_idx == 0 and stop_idx == len(dates):
        return value

    cache_key = (id(value.domain), start_idx, stop_idx)
    domain = ctx.panel_crop_domains.get(cache_key)
    if domain is None:
        domain = ctx.domain_interner.intern(
            PanelDomain(
                dates[start_idx:stop_idx],
                value.domain.instruments,
                value.observation_mask[:, start_idx:stop_idx],
            )
        )
        ctx.panel_crop_domains[cache_key] = domain
    defined = None if value.defined_mask is None else value.defined_mask[:, start_idx:stop_idx]
    return PanelValue(domain, value.values[:, start_idx:stop_idx], defined)


def _panel_policy_output_index(value: PanelValue, run_spec: FactorRunSpec) -> pd.RangeIndex:
    """Preserve the public frame index without materializing the history rows."""
    dates = value.domain.dates
    start_idx = int(dates.searchsorted(pd.Timestamp(run_spec.start_time), side="left"))
    stop_idx = int(dates.searchsorted(pd.Timestamp(run_spec.end_time), side="right"))
    columns = value.domain.long_columns
    start_offset = int(np.searchsorted(columns, start_idx, side="left"))
    stop_offset = int(np.searchsorted(columns, stop_idx, side="left"))
    return pd.RangeIndex(start_offset, stop_offset)


def _panel_value_stats(value: PanelValue) -> _PanelValueStats:
    num_rows = int(value.domain.long_rows.size)
    if not num_rows:
        return _PanelValueStats(0, 0, 0, 1.0, 0.0)

    missing_count = 0
    inf_count = 0
    for row, positions in enumerate(value.domain.observed_positions):
        observed = value.values[row, positions]
        missing_count += int(np.count_nonzero(np.isnan(observed)))
        inf_count += int(np.count_nonzero(np.isinf(observed)))
    return _PanelValueStats(
        num_rows=num_rows,
        num_dates=int(np.count_nonzero(value.observation_mask.any(axis=0))),
        num_instruments=int(np.count_nonzero(value.observation_mask.any(axis=1))),
        missing_ratio=missing_count / num_rows,
        inf_ratio=inf_count / num_rows,
    )


class _EvalContext:
    def __init__(
        self,
        *,
        run_spec: FactorRunSpec,
        qlib_evaluator: QlibExpressionEvaluator,
        required_history_lookback: int = 0,
        provider_run_spec: FactorRunSpec | None = None,
        source_profile_name: str | None = None,
        source_profile_version: str | None = None,
        source_profile_fingerprint: str | None = None,
        batch_state: _BatchEvaluationState | None = None,
        production_provider: bool = False,
        external_fields: ExternalFieldSet | None = None,
    ) -> None:
        self.run_spec = run_spec
        self.external_fields = external_fields
        self.qlib_evaluator = qlib_evaluator
        self.source_profile_name = source_profile_name
        self.source_profile_version = source_profile_version
        self.source_profile_fingerprint = source_profile_fingerprint
        self.batch_state = batch_state
        self.production_provider = production_provider
        self.required_history_lookback = required_history_lookback
        self.domain_interner = (
            batch_state.domain_interner if batch_state is not None else PanelDomainInterner()
        )
        self.panel_crop_domains = batch_state.panel_crop_domains if batch_state is not None else {}
        self.node_value_cache: dict[str, PanelValue] = {}
        self.child_value_frames: list[dict[int, PanelValue]] = []
        self.definedness_masks = (
            batch_state.definedness_masks if batch_state is not None else DefinednessMaskInterner()
        )
        self.uses_observation_continuity = (
            run_spec.history_policy == "instrument_observation_continuity"
        )
        self.qlib_run_spec = provider_run_spec or _resolve_provider_run_spec(
            run_spec,
            required_history_lookback,
        )
        # The production provider declares the market's membership; an
        # injected evaluator has none unless the internal scope sets one.
        membership = active_universe_membership()
        if membership is None and production_provider:
            membership = _provider_universe(self.qlib_run_spec, batch_state)[1]
        self.universe_membership: UniverseMembership | None = membership
        self.batch_run_spec_json = json.dumps(
            run_spec.to_dict(), sort_keys=True, separators=(",", ":")
        )
        self.batch_provider_run_spec_json = json.dumps(
            self.qlib_run_spec.to_dict(), sort_keys=True, separators=(",", ":")
        )


__all__ = [
    "QlibExpressionEvaluator",
    "apply_cross_sectional_mean",
    "apply_cross_sectional_rank",
    "apply_cross_sectional_std",
    "apply_cross_sectional_std_sample",
    "apply_cross_sectional_zscore",
    "apply_cross_sectional_zscore_population",
    "evaluate_factor",
    "evaluate_factor_batch",
    "evaluate_factor_expression",
    "provider_history_start_time",
]
