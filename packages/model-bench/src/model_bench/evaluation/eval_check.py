"""Lightweight contract check for the evaluation stage."""

from __future__ import annotations

import argparse
import json
from typing import Any

from factor_kernel.schemas import validate_prediction_frame
from model_bench.core import build_run_context, resolve_config
from model_bench.core.project import default_config

from .config import resolve_eval_defaults, validate_eval_config
from .evaluator import evaluate_all
from .io import load_prediction_frame, resolve_prediction_paths, save_eval_metrics


def run_eval_contract_check(
    config_path: str,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    """Validate the main evaluator contracts on saved prediction artifacts."""
    config = resolve_config(config_path=config_path, overrides=overrides, stage="eval")
    config = resolve_eval_defaults(config)
    config.setdefault("eval", {})["enabled"] = True

    ctx = build_run_context(config)
    validate_eval_config(config)

    prediction_paths = resolve_prediction_paths(ctx, config["eval"])
    prediction_frames: dict[str, Any] = {}
    for split, path in prediction_paths.items():
        frame = load_prediction_frame(path)
        validate_prediction_frame(frame)
        prediction_frames[split] = frame

    results = evaluate_all(
        prediction_frames=prediction_frames,
        eval_config=config["eval"],
    )

    summary = {
        "stage": "eval_check",
        "status": "completed",
        "run_id": ctx.run_id,
        "prediction_paths": {split: str(path) for split, path in prediction_paths.items()},
        "evaluated_splits": sorted(prediction_frames.keys()),
        "error_metrics": results["error_metrics"],
        "factor_metrics": results["factor_metrics"],
        "backtest_metrics": results["backtest_metrics"],
        "diagnostic_metrics": results["diagnostic_metrics"],
        "ic_rows": {split: int(len(df)) for split, df in results["ic_frames"].items()},
        "rankic_rows": {split: int(len(df)) for split, df in results["rankic_frames"].items()},
        "layer_return_rows": {
            split: int(len(df)) for split, df in results["layer_returns_frames"].items()
        },
        "portfolio_rows": {
            split: int(len(df)) for split, df in results["portfolio_frames"].items()
        },
        "manifest_path": str(ctx.paths.manifests_dir / "eval_check_summary.json"),
    }
    save_eval_metrics(summary, summary["manifest_path"])
    ctx.logger.info(
        "Evaluation contract check completed for splits: %s", summary["evaluated_splits"]
    )
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a lightweight evaluation contract check.")
    parser.add_argument(
        "--config",
        type=str,
        default=default_config("experiment/daily_alpha158_patchtst_1d.yaml"),
        help="Path to a runtime YAML config.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config values using dot notation, e.g. eval.input_run_dir=/path/to/run.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    summary = run_eval_contract_check(
        config_path=args.config,
        overrides=args.overrides,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
