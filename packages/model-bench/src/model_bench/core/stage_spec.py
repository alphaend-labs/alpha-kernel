"""Executable input/output contracts for pipeline stages (SPEC-0004).

Stages communicate only through files in the run directory and through paths
named in the config. That decoupling is deliberate -- it is what lets a stage be
re-run on its own -- but until now the dependencies existed only as prose in
CLAUDE.md. Pointing ``eval.input_run_dir`` at a run without predictions failed
somewhere inside pandas, complaining about a missing column.

A ``StageSpec`` moves those checks to the stage boundary: ``requires`` is
verified before the stage body runs, ``produces`` after it returns.

Three design decisions, per SPEC-0004's open questions:

1. **Requirements resolve, they are not literal paths.** Eval accepts three
   different input routes (this run, ``eval.input_run_dir``, explicit
   ``eval.prediction_paths``), so a requirement carries a resolver over the
   ``RunContext`` and reuses the same resolution the stage itself uses. A
   literal path list could not express it, and duplicating the resolution
   would create a second thing to keep in sync.
2. **``pipeline`` has no spec.** It is a composition of data/train/eval, and
   each of those is checked on its own when the composition runs them.
3. **A skipped stage does not have to produce anything.** ``train`` and
   ``eval`` self-skip when disabled; ``produces`` is only checked for a stage
   that actually ran.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .context import RunContext

__all__ = [
    "STAGE_SPECS",
    "ArtifactRef",
    "StageContractError",
    "StageSpec",
    "check_produces",
    "check_requires",
]


class StageContractError(RuntimeError):
    """Raised when a stage's declared inputs or outputs are not on disk."""


@dataclass(frozen=True)
class ArtifactRef:
    """A named set of files a stage reads or writes.

    ``resolve`` returns an empty list when the reference does not apply to the
    current config (for example the high-frequency data path, whose artifacts
    are named differently). An empty list is "nothing to check", never an error.
    """

    name: str
    resolve: Callable[[RunContext], Sequence[Path]]
    hint: str = ""


@dataclass(frozen=True)
class StageSpec:
    name: str
    requires: tuple[ArtifactRef, ...] = ()
    produces: tuple[ArtifactRef, ...] = ()
    # A stage that will self-skip must not be held to its contract: `train` and
    # `eval` are disabled by default, and demanding their inputs up front would
    # break every data-only run.
    applies: Callable[[RunContext], bool] = lambda ctx: True


# --------------------------------------------------------------------------
# Resolvers
# --------------------------------------------------------------------------


def _output_path(ctx: RunContext, key: str) -> list[Path]:
    """Resolve an ``outputs.<key>`` path, skipping templated or unset values."""
    raw = ctx.config.get("outputs", {}).get(key)
    if not raw:
        return []
    value = str(raw)
    # Templated outputs (``{...}``) are expanded downstream.
    if "{" in value and "}" in value:
        return []
    return [Path(value)]


def _daily_provider_uri(ctx: RunContext) -> list[Path]:
    raw = ctx.config.get("data", {}).get("provider_uri")
    return [Path(str(raw)).expanduser()] if raw else []


def _daily_data_outputs(ctx: RunContext) -> list[Path]:
    return _output_path(ctx, "feature_panel_path") + _output_path(ctx, "dataset_path")


def _training_dataset(ctx: RunContext) -> list[Path]:
    return _output_path(ctx, "dataset_path")


def _val_predictions(ctx: RunContext) -> list[Path]:
    return [ctx.paths.predictions_dir / "val_predictions.parquet"]


def _eval_prediction_inputs(ctx: RunContext) -> list[Path]:
    from model_bench.evaluation.io import resolve_prediction_paths

    return list(resolve_prediction_paths(ctx, ctx.config.get("eval", {})).values())


def _eval_metrics(ctx: RunContext) -> list[Path]:
    return [ctx.paths.metrics_dir / "eval_metrics.json"]


def _stage_enabled(section: str) -> Callable[[RunContext], bool]:
    def predicate(ctx: RunContext) -> bool:
        return bool(ctx.config.get(section, {}).get("enabled", False))

    return predicate


# --------------------------------------------------------------------------
# The contracts
# --------------------------------------------------------------------------

STAGE_SPECS: dict[str, StageSpec] = {
    "data": StageSpec(
        name="data",
        requires=(
            ArtifactRef(
                name="qlib provider directory",
                resolve=_daily_provider_uri,
                hint="Set data.provider_uri to a local Qlib data root.",
            ),
        ),
        produces=(ArtifactRef(name="daily data artifacts", resolve=_daily_data_outputs),),
    ),
    "train": StageSpec(
        name="train",
        requires=(
            ArtifactRef(
                name="window dataset",
                resolve=_training_dataset,
                hint="Run the data stage first, or point outputs.dataset_path at an existing .npz.",
            ),
        ),
        produces=(ArtifactRef(name="validation predictions", resolve=_val_predictions),),
        applies=_stage_enabled("train"),
    ),
    "eval": StageSpec(
        name="eval",
        requires=(
            ArtifactRef(
                name="prediction frames",
                resolve=_eval_prediction_inputs,
                hint=(
                    "Run the train stage first, or set eval.input_run_dir / "
                    "eval.prediction_paths to a run that has predictions."
                ),
            ),
        ),
        produces=(ArtifactRef(name="evaluation metrics", resolve=_eval_metrics),),
        applies=_stage_enabled("eval"),
    ),
}


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def _missing(ctx: RunContext, refs: Sequence[ArtifactRef]) -> list[str]:
    problems: list[str] = []
    for ref in refs:
        absent = [path for path in ref.resolve(ctx) if not path.exists()]
        if absent:
            listed = "\n".join(f"      {path}" for path in absent)
            detail = f"  {ref.name}:\n{listed}"
            if ref.hint:
                detail += f"\n      -> {ref.hint}"
            problems.append(detail)
    return problems


def check_requires(spec: StageSpec, ctx: RunContext) -> None:
    """Fail at the stage boundary when a declared input is absent."""
    problems = _missing(ctx, spec.requires)
    if problems:
        raise StageContractError(
            f"Stage {spec.name!r} is missing required inputs:\n" + "\n".join(problems)
        )


def check_produces(spec: StageSpec, ctx: RunContext, result: dict[str, Any]) -> None:
    """Fail when a stage reports success without writing what it declared.

    A stage that reported ``status: skipped`` is exempt: ``train`` and ``eval``
    self-skip when disabled, and skipping is a legitimate outcome.
    """
    if str(result.get("status", "")).strip().lower() == "skipped":
        return

    problems = _missing(ctx, spec.produces)
    if problems:
        raise StageContractError(
            f"Stage {spec.name!r} completed without producing its declared outputs:\n"
            + "\n".join(problems)
        )
