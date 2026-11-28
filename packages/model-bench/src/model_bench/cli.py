"""Unified config-driven command line entrypoint."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from model_bench.core.project import default_config

SUBCOMMANDS = ("validate", "ablation", "dataset", "checkpoint-audit")


def build_checkpoint_audit_parser() -> argparse.ArgumentParser:
    """Build the post-hoc checkpoint trajectory audit parser."""
    parser = argparse.ArgumentParser(
        prog="model-bench checkpoint-audit",
        description=(
            "Replay retained epoch checkpoints and measure validation-test metric "
            "relationships without changing checkpoint selection."
        ),
    )
    parser.add_argument("run_dir", help="Completed run containing resolved_config.yaml.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--split",
        dest="splits",
        action="append",
        default=None,
        help="Split to replay; repeat as needed. Defaults to valid and test.",
    )
    parser.add_argument("--checkpoint-pattern", default="epoch_*.pt")
    parser.add_argument("--device", default=None, help="Optional runtime device override.")
    parser.add_argument(
        "--recent-window",
        dest="recent_windows",
        action="append",
        type=int,
        default=None,
        help="Recent validation window in trading days; repeatable. Defaults to 20 and 60.",
    )
    backtest_group = parser.add_mutually_exclusive_group()
    backtest_group.add_argument(
        "--backtest",
        dest="backtest",
        action="store_true",
        help="Run the configured backtest engine for every retained epoch (expensive).",
    )
    backtest_group.add_argument(
        "--no-backtest",
        dest="backtest",
        action="store_false",
        help="Only compute predictive diagnostics (the default).",
    )
    parser.set_defaults(backtest=False)
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Persist every epoch/split prediction frame (large).",
    )
    return parser


def build_validate_parser() -> argparse.ArgumentParser:
    """Build the parser for the ``validate`` subcommand."""
    parser = argparse.ArgumentParser(
        prog="model-bench validate",
        description=(
            "Resolve configs and check them against the structural spec "
            "without creating a run directory."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="One or more YAML config paths.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config values using dot notation, applied to every path.",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help=(
            "Also run the stage semantic validators (train/eval). These touch the "
            "filesystem, so they are off by default and unsuitable for CI sweeps."
        ),
    )
    return parser


def build_ablation_parser() -> argparse.ArgumentParser:
    """Build the declarative ablation planning parser."""
    parser = argparse.ArgumentParser(
        prog="model-bench ablation",
        description="Materialize a validated ablation plan without starting a run.",
    )
    subparsers = parser.add_subparsers(dest="action", required=True)
    materialize = subparsers.add_parser(
        "materialize",
        help="Resolve a YAML/JSON plan and write its manifest and configs.",
    )
    materialize.add_argument("plan", help="Path to a .yaml, .yml, or .json ablation plan.")
    materialize.add_argument(
        "--output-dir",
        required=True,
        help="Directory receiving manifest.json and resolved run configs.",
    )
    materialize.add_argument(
        "--force",
        action="store_true",
        help="Allow replacing a manifest from a different plan digest.",
    )

    execute = subparsers.add_parser(
        "execute",
        help="Run materialized configs through the train/evaluate pipeline.",
    )
    execute.add_argument("manifest", help="Path to a materialized manifest.json.")
    execute.add_argument(
        "--state-path",
        default=None,
        help="Optional path for resumable execution state.",
    )
    execute.add_argument(
        "--no-resume",
        action="store_true",
        help="Run every item again instead of reusing successful/skipped items.",
    )
    execute.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop scheduling new runs after the first failed run.",
    )
    execute.add_argument(
        "--comparison-json",
        default=None,
        help="Optional output path for the row-oriented comparison JSON.",
    )
    execute.add_argument(
        "--comparison-csv",
        default=None,
        help="Optional output path for the flat comparison CSV.",
    )
    execute.add_argument(
        "--comparison-tex",
        default=None,
        help="Optional output path for the LaTeX comparison table.",
    )
    execute.add_argument(
        "--table-metric",
        action="append",
        default=None,
        help=(
            "Metric prefix to include in the LaTeX table; repeat for multiple columns. "
            "Defaults to RankIC and available strategy metrics."
        ),
    )
    execute.add_argument(
        "--tex-caption",
        default="Ablation comparison",
        help="Caption for the generated LaTeX table.",
    )
    execute.add_argument(
        "--devices",
        default=None,
        help=(
            "Comma-separated exclusive device pool, e.g. cuda:1,cuda:5. "
            "Omit for serial in-process execution."
        ),
    )
    execute.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum concurrent runs; defaults to the number of devices.",
    )
    return parser


def build_dataset_parser() -> argparse.ArgumentParser:
    """Build the canonical-dataset store parser (materialize / inspect)."""
    parser = argparse.ArgumentParser(
        prog="model-bench dataset",
        description=(
            "Materialize canonical datasets from the warehouse's ClickHouse tables into a "
            "parquet store that runs read through reference.dataset_store."
        ),
    )
    subparsers = parser.add_subparsers(dest="action", required=True)
    materialize = subparsers.add_parser(
        "materialize",
        help="Pull one dataset from ClickHouse and upsert it into the store.",
    )
    materialize.add_argument(
        "--config",
        default=default_config("config.yaml"),
        help="Config carrying the ClickHouse settings (reference.clickhouse etc.).",
    )
    materialize.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config values using dot notation.",
    )
    materialize.add_argument("--dataset", required=True, help="Catalog dataset name.")
    materialize.add_argument(
        "--root",
        required=True,
        help="Store root; the file lands at <root>/<dataset>/v<version>/data.parquet.",
    )
    materialize.add_argument("--start", default=None, help="Window start (YYYY-MM-DD).")
    materialize.add_argument("--end", default=None, help="Window end (YYYY-MM-DD).")
    materialize.add_argument(
        "--as-of", default=None, help="Interval datasets: rows holding on this date."
    )
    materialize.add_argument(
        "--instruments-file",
        default=None,
        help="Text file with one symbol per line (any format); omit for every instrument.",
    )
    materialize.add_argument(
        "--filter",
        action="append",
        default=[],
        metavar="COLUMN=V1[,V2…]",
        help="Equality filter on a catalog column; repeatable.",
    )
    materialize.add_argument(
        "--replace",
        action="store_true",
        help="Overwrite the stored file instead of merging on the row key.",
    )

    inspect = subparsers.add_parser(
        "inspect", help="Print a stored dataset's stamp and provenance."
    )
    inspect.add_argument("--dataset", required=True)
    inspect.add_argument("--root", required=True)
    return parser


def _parse_dataset_filters(items: list[str]) -> dict[str, list[str]]:
    filters: dict[str, list[str]] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--filter expects COLUMN=V1[,V2…], got {item!r}")
        column, raw = item.split("=", 1)
        values = [value.strip() for value in raw.split(",") if value.strip()]
        if not column.strip() or not values:
            raise ValueError(f"--filter expects COLUMN=V1[,V2…], got {item!r}")
        filters[column.strip()] = values
    return filters


def run_dataset(argv: list[str]) -> int:
    """Materialize or inspect canonical datasets; return a process exit code."""
    args = build_dataset_parser().parse_args(argv)

    from data_connector.catalog import load_catalog
    from data_connector.connectors import materialize_dataset, read_store_metadata, store_path

    if args.action == "inspect":
        try:
            path = store_path(args.root, load_catalog().dataset(args.dataset))
            payload = {"path": str(path), **read_store_metadata(path)}
        except Exception as error:  # noqa: BLE001 - report a CLI-friendly failure
            print(f"FAIL  {args.dataset}\n{error}", file=sys.stderr)
            return 1
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return 0

    if args.action == "materialize":
        from data_connector.connectors import ClickHouseConnector
        from model_bench.core.config import resolve_config
        from model_bench.data.connector import resolve_clickhouse_settings

        try:
            config = resolve_config(config_path=args.config, overrides=args.overrides)
            instruments = None
            if args.instruments_file:
                with open(args.instruments_file, encoding="utf-8") as handle:
                    instruments = [
                        line.split(",")[0].strip()
                        for line in handle
                        if line.strip() and not line.startswith("#")
                    ]
            summary = materialize_dataset(
                args.dataset,
                source=ClickHouseConnector(resolve_clickhouse_settings(config)),
                root=args.root,
                instruments=instruments,
                start=args.start,
                end=args.end,
                as_of=args.as_of,
                filters=_parse_dataset_filters(args.filter) or None,
                replace=args.replace,
            )
        except Exception as error:  # noqa: BLE001 - report a CLI-friendly failure
            print(f"FAIL  {args.dataset}\n{error}", file=sys.stderr)
            return 1
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        return 0

    raise ValueError(f"Unsupported dataset action: {args.action!r}")


def run_ablation(argv: list[str]) -> int:
    """Materialize a declarative ablation plan; return a process exit code."""
    args = build_ablation_parser().parse_args(argv)

    if args.action == "materialize":
        from model_bench.core.ablation import AblationPlan

        try:
            manifest = AblationPlan.from_file(args.plan).materialize(
                args.output_dir,
                force=args.force,
            )
        except Exception as error:  # noqa: BLE001 - report a CLI-friendly failure
            print(f"FAIL  {args.plan}\n{error}", file=sys.stderr)
            return 1

        print(json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2, default=str))
        return 0

    if args.action == "execute":
        from model_bench.core.ablation_runner import run_ablation_manifest

        try:
            report = run_ablation_manifest(
                args.manifest,
                state_path=args.state_path,
                resume=not args.no_resume,
                fail_fast=args.fail_fast,
                comparison_json=args.comparison_json,
                comparison_csv=args.comparison_csv,
                comparison_tex=args.comparison_tex,
                tex_caption=args.tex_caption,
                table_metric_patterns=(
                    tuple(args.table_metric) if args.table_metric is not None else None
                ),
                devices=args.devices,
                max_workers=args.max_workers,
            )
        except Exception as error:  # noqa: BLE001 - report a CLI-friendly failure
            print(f"FAIL  {args.manifest}\n{error}", file=sys.stderr)
            return 1

        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, default=str))
        return 1 if report.status == "failed" else 0

    raise ValueError(f"Unsupported ablation action: {args.action!r}")


def run_checkpoint_audit(argv: list[str]) -> int:
    """Run the diagnostic-only checkpoint trajectory audit."""
    args = build_checkpoint_audit_parser().parse_args(argv)
    _configure_checkpoint_audit_logging()
    from model_bench.training.checkpoint_audit import run_checkpoint_trajectory_audit

    try:
        summary = run_checkpoint_trajectory_audit(
            args.run_dir,
            output_dir=args.output_dir,
            splits=args.splits or ("valid", "test"),
            checkpoint_pattern=args.checkpoint_pattern,
            device=args.device,
            include_backtest=args.backtest,
            recent_windows=args.recent_windows or (20, 60),
            save_predictions=args.save_predictions,
        )
    except Exception as error:  # noqa: BLE001 - report a CLI-friendly failure
        print(f"FAIL  {args.run_dir}\n{error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


def _configure_checkpoint_audit_logging() -> None:
    """Configure one human-readable INFO stream for checkpoint audits."""
    logger = logging.getLogger("model_bench")
    logger.setLevel(logging.INFO)
    if not any(isinstance(handler, logging.StreamHandler) for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)


def run_validate(argv: list[str]) -> int:
    """Validate configs; return a process exit code."""
    args = build_validate_parser().parse_args(argv)

    from model_bench.core.config import resolve_config

    failures: list[str] = []
    for path in args.paths:
        try:
            config = resolve_config(config_path=path, overrides=args.overrides)
            if args.deep:
                _validate_stage_semantics(config)
        except Exception as error:  # noqa: BLE001 - reported per path, not raised
            failures.append(path)
            print(f"FAIL  {path}\n{error}\n", file=sys.stderr)
        else:
            print(f"OK    {path}")

    total = len(args.paths)
    print(f"\n{total - len(failures)}/{total} configs valid.")
    return 1 if failures else 0


def _validate_stage_semantics(config: dict) -> None:
    """Run the stage-owned semantic validators over a resolved config."""
    from model_bench.evaluation.config import resolve_eval_defaults, validate_eval_config
    from model_bench.training.config import resolve_train_defaults, validate_train_config

    validate_train_config(resolve_train_defaults(config))
    validate_eval_config(resolve_eval_defaults(config))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description="model-bench unified CLI")
    parser.add_argument(
        "--config",
        type=str,
        default=default_config("experiment/daily_alpha158_patchtst_1d.yaml"),
        help="Path to a runtime YAML config.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        choices=["data", "train", "eval", "pipeline"],
        help="Stage to run. Defaults to runtime.stage in config.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config values using dot notation, e.g. train.enabled=true.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint.

    The stage-running form stays flag-only for backward compatibility
    (``model-bench --config X --stage train``); subcommands are dispatched
    by looking at the first argument.
    """
    argv = list(sys.argv[1:]) if argv is None else list(argv)
    handlers = {
        "validate": run_validate,
        "ablation": run_ablation,
        "dataset": run_dataset,
        "checkpoint-audit": run_checkpoint_audit,
    }
    if argv and argv[0] in SUBCOMMANDS:
        raise SystemExit(handlers[argv[0]](argv[1:]))

    args = build_parser().parse_args(argv)

    from model_bench.core import build_run_context, resolve_config, run_stage

    config = resolve_config(
        config_path=args.config,
        overrides=args.overrides,
        stage=args.stage,
    )
    ctx = build_run_context(config)
    stage = args.stage or str(config["runtime"].get("stage", "pipeline"))

    ctx.logger.info("Resolved config digest: %s", ctx.config_digest[:8])
    ctx.logger.info("Run directory: %s", ctx.paths.run_dir)

    result = run_stage(stage, ctx)
    ctx.logger.info("Stage result: %s", json.dumps(result, ensure_ascii=False, default=str))
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
