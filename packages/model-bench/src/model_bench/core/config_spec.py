"""Structural specification for the resolved runtime config.

This module owns the **structural** contract of a resolved config: which
top-level sections exist, which keys each modeled section accepts, and what
type each key holds. It deliberately does **not** own semantic cross-field
rules -- those stay with the stage that can act on them:

- ``model_bench.training.config.validate_train_config`` -- training rules
  (IC losses require ``batch_mode='by_datetime'``, ``primary_metric != 'ic'``,
  backend support, ...).
- ``model_bench.evaluation.config.validate_eval_config`` -- evaluation
  rules, including filesystem existence checks.

Splitting it this way keeps structural validation cheap and side-effect free,
so it can run on every ``resolve_config`` call and across the whole
``configs/experiment/`` tree in CI without touching the filesystem.

Coverage is intentionally partial (see internal issue #132, batch 1). Sections that are
owned by another contract are accepted as opaque mappings rather than
re-modeled here:

- ``train.kronos`` -- defaults owned by ``training/config.py``.
- ``eval.backtest`` and top-level ``backtest`` -- except the portfolio accounting
  contract version and daily cost keys (validated below), defaults owned by
  ``factor_kernel.portfolio`` (``resolve_portfolio_v1_backtest_defaults``) and
  documented in ``docs/reference/portfolio_backtest_v1_config_reference.md``.
- ``factor_combination.training`` and ``factor_combination.weight_estimation`` --
  method-specific semantics owned by the corresponding factor-kernel estimator.
- the data-side sections (``data``, ``dataset``, ``paths``, ``outputs``, ...) --
  scheduled for batch 2 so that tightening them can land with its own
  config-cleanup PR.

Unknown keys inside a modeled section are rejected, and unknown *top-level*
sections are rejected too. That is what catches the failure this module exists
for: ``--set train.enabld=true`` silently creating a dead key, or
``--set trian.enabled=true`` silently creating a dead top-level section.
"""

from __future__ import annotations

import difflib
from copy import deepcopy
from pathlib import Path
from types import UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, ValidationError

__all__ = [
    "ConfigValidationError",
    "ExperimentConfig",
    "allowed_fields_index",
    "validate_config",
]


class ConfigValidationError(ValueError):
    """Raised when a resolved config violates the structural spec."""


class _Strict(BaseModel):
    """Base for modeled sections: unknown keys are an error."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------
# Framework sections
# --------------------------------------------------------------------------


class ExperimentSection(_Strict):
    name: str | None = None
    tags: list[str] = []


class RuntimeSection(_Strict):
    seed: int = 42
    log_level: str = "INFO"
    device: str = "auto"
    stage: str = "pipeline"

    # Injected by resolve_config after merging; part of the resolved artifact.
    config_path: str | None = None
    resolved_at: str | None = None
    config_digest: str | None = None
    contract_digest: str | None = None
    # The ``${root}`` values this run expanded (``{"data_root": "/..."}``); not part of any digest.
    config_roots: dict[str, str] | None = None
    # Which root each ``${root}`` value named (``{"data.provider_uri": "data_root"}``), so digests
    # map paths by their root even when two roots share a directory; not part of any digest.
    config_root_sources: dict[str, str] | None = None


class ArtifactsSection(_Strict):
    root_dir: str = "artifacts"
    run_name: str | None = None
    save_resolved_config: bool = True


class ContractSection(_Strict):
    name: str | None = None
    schema_version: str = "1"
    enforce: bool = False
    comparison_group: str | None = None
    # None means the standard semantic sections; profiles may narrow or extend
    # this list when their comparison contract has a deliberate exception.
    locked_paths: list[str] | None = None


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


class ModelSection(_Strict):
    name: str | None = None
    family: str = "window_seq"
    module_path: str | None = None
    build_fn: str = "build_model"
    input_key: str = "X"
    target_key: str = "y"
    output_dim: int | None = None
    task_type: str = "regression"
    # Model hyper-parameters are the vendored model's own contract.
    params: dict[str, Any] = {}


class LossSection(_Strict):
    name: str = "mse"
    delta: float | None = None
    ic_weight: float | None = None
    mse_weight: float | None = None
    min_group_size: int | None = None


class MetricSection(_Strict):
    names: list[str] = ["mse"]


class OptimizerSection(_Strict):
    name: str = "adam"
    betas: list[float] = [0.9, 0.999]
    eps: float = 1.0e-8


class SchedulerSection(_Strict):
    name: str = "none"
    t_max: int | None = None
    eta_min: float | None = None


class CheckpointingSection(_Strict):
    retain_epochs: bool = False
    interval: int = 1
    include_optimizer_state: bool = False


class TabularSection(_Strict):
    input_mode: Literal["last_step", "flatten"] = "last_step"
    missing_policy: Literal["native", "median", "raise"] = "native"
    target_horizons: list[str] | None = None
    feature_preprocess: dict[str, Any] = {}
    target_transform: Literal[
        "raw_return",
        "cross_section_rank",
        "centered_cross_section_rank",
        "alphaloop_cs_rank",
        "relevance_bucket",
    ] = "raw_return"
    rank_bins: int = 10
    target_rank_scale: float = 1.0
    date_equal_weight: bool = False
    n_jobs: int = 0


class TrainSection(_Strict):
    enabled: bool = False
    backend: str = "pytorch"
    batch_size: int = 256
    batch_mode: str = "sample"
    num_workers: int = 0
    prefetch_factor: int | None = 2
    persistent_workers: bool = False
    pin_memory: bool = True
    shuffle_train: bool = True
    lazy_load_dataset: bool = False
    max_epochs: int = 10
    patience: int = 5
    lr: float = 1.0e-4
    weight_decay: float = 0.0
    grad_clip_norm: float | None = None
    amp: bool = False
    progress_log_interval: int = 0
    primary_metric: str | None = None

    model: ModelSection = ModelSection()
    loss: LossSection = LossSection()
    metric: MetricSection = MetricSection()
    optimizer: OptimizerSection = OptimizerSection()
    scheduler: SchedulerSection = SchedulerSection()
    checkpointing: CheckpointingSection = CheckpointingSection()
    tabular: TabularSection = TabularSection()

    # Kronos runs a separate pipeline with its own ~30-key contract; defaults
    # live in training/config.py. Batch 2 may model it.
    kronos: dict[str, Any] = {}


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


class PlotsSection(_Strict):
    enabled: bool = True
    save_rankic_curve: bool = True
    save_layered_backtest: bool = True
    save_error_plot: bool = True
    save_impact_cost_sensitivity: bool = True


class NeutralizationExposureSection(_Strict):
    name: str
    column: str
    kind: Literal["categorical", "continuous"]
    transform: Literal["identity", "log"] = "identity"


class NeutralizationSection(_Strict):
    """Daily cross-sectional OLS envelope; numerics are owned by factor_kernel (SPEC-0007)."""

    enabled: bool = False
    exposures: list[NeutralizationExposureSection] = []
    min_observations: int = 30
    min_residual_dof: int = 10
    missing_exposure_policy: Literal["drop", "raise"] = "drop"
    insufficient_policy: Literal["raise", "nan"] = "raise"


class EvalNeutralizationSection(NeutralizationSection):
    """Eval-stage neutralization of the prediction frame before metrics and backtest.

    ``exposure_panel_path`` is a filesystem location and stays out of the contract
    digest. ``exposure_digest`` pins the content of the exposure rows the stage
    reads (``factor_kernel.factors.exposure_panel_digest`` over the predicted keys)
    and is semantic: it enters the contract digest and a mismatch fails the stage.
    """

    exposure_panel_path: str | None = None
    exposure_digest: str | None = None


class EvalSection(_Strict):
    enabled: bool = False
    input_run_dir: str | None = None
    prediction_paths: dict[str, Any] = {}
    prediction_splits: list[str] = ["valid", "test"]
    feature_panel_path: str | None = None
    benchmark_panel_path: str | None = None
    load_feature_panel: bool = False
    horizons: list[Any] | None = None
    # A bare list is the legacy shorthand normalized by resolve_eval_defaults.
    metrics: dict[str, Any] | list[str] = {}
    # Owned by factor_kernel.portfolio + the layered engine.
    backtest: dict[str, Any] = {}
    neutralization: EvalNeutralizationSection = EvalNeutralizationSection()
    plots: PlotsSection = PlotsSection()


# --------------------------------------------------------------------------
# Factor-combination experiments
# --------------------------------------------------------------------------


class FactorCombinationSection(_Strict):
    """Shared structural envelope; method-specific estimator options stay opaque."""

    method: str
    normalization: str = "qlib_cs_rank"
    missing_policy: str = "neutral"
    min_available_components: int = 1
    min_active_components: int | None = None
    composite_id: str
    composite_name: str
    neutralization: NeutralizationSection = NeutralizationSection()
    weight_estimation: dict[str, Any] = {}
    training: dict[str, Any] = {}


class PortfolioMetricsSection(_Strict):
    portfolio: list[str] = []


# --------------------------------------------------------------------------
# Top level
# --------------------------------------------------------------------------


class ExperimentConfig(_Strict):
    """A fully resolved runtime config.

    Framework sections are modeled; data-side sections are accepted as opaque
    mappings until batch 2 tightens them. Adding a genuinely new top-level
    section is a spec change: declare it here in the same PR.
    """

    experiment: ExperimentSection = ExperimentSection()
    runtime: RuntimeSection = RuntimeSection()
    artifacts: ArtifactsSection = ArtifactsSection()
    contract: ContractSection = ContractSection()
    train: TrainSection = TrainSection()
    eval: EvalSection = EvalSection()

    # Data-side sections: structurally required to be mappings, contents free.
    data: dict[str, Any] = {}
    dataset: dict[str, Any] = {}
    paths: dict[str, Any] = {}
    outputs: dict[str, Any] = {}
    split: dict[str, Any] = {}
    labels: dict[str, Any] = {}
    features: dict[str, Any] = {}
    preprocess: dict[str, Any] = {}
    trading_filter: dict[str, Any] = {}
    reference: dict[str, Any] = {}

    # Factor-combination experiment sections. Backtest internals remain owned
    # by factor-kernel; the shared combination envelope is modeled here.
    factor_combination: FactorCombinationSection | None = None
    backtest: dict[str, Any] = {}
    metrics: PortfolioMetricsSection | None = None

    # ClickHouse connection for the live upstream warehouse tables (address from CH_HOST).
    clickhouse: dict[str, Any] = {}


# --------------------------------------------------------------------------
# Validation entrypoint
# --------------------------------------------------------------------------


def _model_classes(annotation: Any) -> list[type[BaseModel]]:
    """Collect BaseModel subclasses reachable from a field annotation."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    origin = get_origin(annotation)
    if origin in (Union, UnionType, Annotated) or origin is not None:
        found: list[type[BaseModel]] = []
        for arg in get_args(annotation):
            found.extend(_model_classes(arg))
        return found
    return []


def allowed_fields_index(
    model: type[BaseModel] = ExperimentConfig,
    prefix: str = "",
    index: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Map every modeled dotted path to the field names it accepts.

    Used for typo suggestions and as the source for spec documentation.
    """
    index = {} if index is None else index
    if prefix in index:
        return index
    index[prefix] = tuple(model.model_fields)
    for field_name, field in model.model_fields.items():
        child_prefix = f"{prefix}.{field_name}" if prefix else field_name
        for child in _model_classes(field.annotation):
            allowed_fields_index(child, child_prefix, index)
    return index


def _suggest(key: str, candidates: tuple[str, ...]) -> str:
    matches = difflib.get_close_matches(key, candidates, n=1, cutoff=0.6)
    return f" (did you mean {matches[0]!r}?)" if matches else ""


def _format_errors(error: ValidationError) -> list[str]:
    index = allowed_fields_index()
    lines: list[str] = []
    for item in error.errors():
        loc = tuple(str(part) for part in item["loc"])
        dotted = ".".join(loc) or "<root>"
        if item["type"] == "extra_forbidden":
            parent = ".".join(loc[:-1])
            hint = _suggest(loc[-1], index.get(parent, ()))
            scope = "top-level section" if not parent else f"key under {parent!r}"
            lines.append(f"  {dotted}: unknown {scope}{hint}")
        else:
            lines.append(f"  {dotted}: {item['msg']}")
    return lines


def validate_config(config: dict[str, Any], *, source: str | Path | None = None) -> None:
    """Validate a resolved config against the structural spec.

    The config is validated on a copy and never mutated: coercions performed by
    pydantic are discarded, so this call can only ever raise, never change
    downstream behavior.
    """
    try:
        ExperimentConfig.model_validate(deepcopy(config))
    except ValidationError as error:
        where = f" for {source}" if source else ""
        detail = "\n".join(_format_errors(error))
        raise ConfigValidationError(
            f"Config validation failed{where}:\n{detail}\n\n"
            "Structural keys are declared in model_bench/core/config_spec.py; "
            "adding a new key or section is a spec change that belongs in the same PR."
        ) from error

    from factor_kernel.portfolio.costs import cost_spec_from_config

    from .config_contract import DAILY_ACCOUNT_CONTRACT_VERSION, LISTING_AGE_BASIS

    trading_filter = config.get("trading_filter", {})
    if (
        "listing_age_basis" in trading_filter
        and trading_filter["listing_age_basis"] != LISTING_AGE_BASIS
    ):
        raise ConfigValidationError(
            f"trading_filter.listing_age_basis must be {LISTING_AGE_BASIS!r} when declared."
        )

    eval_backtest = config.get("eval", {}).get("backtest", {})
    for backtest in (eval_backtest, config.get("backtest", {})):
        if not isinstance(backtest, dict):
            continue
        # Framework evaluation defaults to layered, which shares the daily cost
        # schema. Keep other engines' cost schemas opaque unless they explicitly
        # claim the daily cost_mode contract.
        engine = str(backtest.get("engine", "layered")).strip().lower()
        execution = backtest.get("execution")
        if (
            engine == "portfolio_v1"
            and isinstance(execution, dict)
            and "accounting_profile" in execution
        ):
            raise ConfigValidationError(
                "portfolio_v1 execution.accounting_profile has been removed. "
                "Remove the key when migrating to daily account bookkeeping. "
                "Use the original release to replay a historical forward_return run."
            )
        declares_mode = "cost_mode" in backtest or any(
            isinstance(section, dict) and "cost_mode" in section
            for section in (backtest.get("costs"), backtest.get("execution"))
        )
        if engine not in {"portfolio_v1", "layered"} and not declares_mode:
            continue
        try:
            costs = cost_spec_from_config(backtest)
            if costs.cost_mode != "legacy" and engine != "portfolio_v1":
                raise ValueError(
                    "costs.cost_mode='separate_slippage' is supported only by portfolio_v1."
                )
        except ValueError as error:
            raise ConfigValidationError(f"Invalid daily cost configuration: {error}") from error
        if engine == "portfolio_v1" and backtest is eval_backtest:
            version = backtest.get("accounting_contract_version")
            if type(version) is not int or version != DAILY_ACCOUNT_CONTRACT_VERSION:
                raise ConfigValidationError(
                    "portfolio_v1 requires eval.backtest.accounting_contract_version: "
                    f"{DAILY_ACCOUNT_CONTRACT_VERSION}. Inherit "
                    "configs/defaults/evaluation/portfolio_v1.yaml or set the version explicitly. "
                    "For historical digest inspection, use resolve_config(..., validate=False)."
                )
