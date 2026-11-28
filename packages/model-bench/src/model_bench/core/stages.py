"""Stage dispatcher for config-driven benchmark execution."""

from __future__ import annotations

from typing import Any

from .artifact_spec import write_stage_summary
from .context import RunContext
from .stage_spec import STAGE_SPECS, check_produces, check_requires


def run_stage(stage: str, ctx: RunContext) -> dict[str, Any]:
    """Dispatch a named stage, enforcing its SPEC-0004 contract around it."""
    stage = stage.lower().strip()
    runners = {
        "data": run_data_stage,
        "train": run_train_stage,
        "eval": run_eval_stage,
        "pipeline": run_pipeline_stage,
    }
    runner = runners.get(stage)
    if runner is None:
        raise ValueError(f"Unsupported stage: {stage}")

    # `pipeline` has no spec of its own: it composes the leaf stages, and each
    # of those is checked when the composition dispatches it back through here.
    spec = STAGE_SPECS.get(stage)
    if spec is not None and not spec.applies(ctx):
        spec = None
    if spec is not None:
        check_requires(spec, ctx)

    result = runner(ctx)

    if spec is not None:
        check_produces(spec, ctx, result)
    return result


def run_data_stage(ctx: RunContext) -> dict[str, Any]:
    """Run the existing data module with the resolved config."""
    data_source = str(ctx.config.get("data", {}).get("source", "")).strip().lower()
    if data_source == "highfreq":
        raise ValueError(
            "data.source=highfreq is no longer supported: the minute pipeline was removed "
            "from this repository (internal #466); its last version is the internal tag highfreq-final, "
            "not part of the public repository."
        )

    from model_bench.data.config import validate_data_config
    from model_bench.data.dataset import build_feature_panel, build_window_dataset

    ctx.logger.info("Running data stage.")
    validate_data_config(ctx.config)

    feature_df, feature_cols, feature_stats = build_feature_panel(ctx.config)
    dataset = build_window_dataset(ctx.config)

    summary = {
        "stage": "data",
        "status": "completed",
        "feature_panel_shape": list(feature_df.shape),
        "num_features": len(feature_cols),
        "dataset_shapes": {
            "X": list(dataset["X"].shape),
            "y": list(dataset["y"].shape),
        },
        "feature_stats": feature_stats,
    }
    _write_stage_summary(ctx, "data_stage_summary.json", summary)
    ctx.logger.info("Data stage completed.")
    return summary


def run_train_stage(ctx: RunContext) -> dict[str, Any]:
    """Run the training stage if enabled."""
    train_cfg = ctx.config.get("train", {})
    if not train_cfg.get("enabled", False):
        ctx.logger.info("Training is disabled; skipping train stage.")
        return {"stage": "train", "status": "skipped"}

    from model_bench.training.pipeline import run_train_pipeline

    return run_train_pipeline(ctx)


def run_eval_stage(ctx: RunContext) -> dict[str, Any]:
    """Run the evaluation stage if enabled."""
    eval_cfg = ctx.config.get("eval", {})
    if not eval_cfg.get("enabled", False):
        ctx.logger.info("Evaluation is disabled; skipping eval stage.")
        return {"stage": "eval", "status": "skipped"}

    from model_bench.evaluation.pipeline import run_eval_pipeline

    return run_eval_pipeline(ctx)


def run_pipeline_stage(ctx: RunContext) -> dict[str, Any]:
    """Run the end-to-end pipeline with optional train/eval stages."""
    # Dispatch back through run_stage so each leaf stage is held to its
    # SPEC-0004 contract here exactly as it would be when run on its own.
    results: dict[str, Any] = {}
    results["data"] = run_stage("data", ctx)
    results["train"] = run_stage("train", ctx)
    results["eval"] = run_stage("eval", ctx)
    _write_stage_summary(ctx, "pipeline_summary.json", results)
    return results


def _write_stage_summary(ctx: RunContext, filename: str, payload: dict[str, Any]) -> None:
    write_stage_summary(ctx.paths.manifests_dir, filename, payload)
