"""Concrete train/evaluate runner for materialized ablation plans.

The planner and executor deliberately do not know about a benchmark pipeline.
This module is the first concrete adapter: it loads each resolved config, builds
the normal run context, executes the existing end-to-end pipeline, and writes a
small comparison artifact alongside the durable execution state.
"""

from __future__ import annotations

import csv
import json
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from .ablation import AblationManifest, AblationRun
from .ablation_executor import AblationExecutionReport, AblationExecutor
from .config import compute_config_digest
from .config_contract import compute_contract_digest, validate_contract
from .config_spec import validate_config
from .context import build_run_context
from .stages import run_stage


def _json_safe(value: Any) -> Any:
    """Return a JSON-compatible representation for comparison artifacts."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and callable(value.item):
        return _json_safe(value.item())
    if hasattr(value, "tolist") and callable(value.tolist):
        return _json_safe(value.tolist())
    return str(value)


def _flatten_scalars(value: Any, prefix: str, output: dict[str, Any]) -> None:
    """Flatten nested metric mappings while omitting non-scalar artifacts."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            _flatten_scalars(child, child_prefix, output)
        return
    if isinstance(value, (list, tuple)):
        return
    if value is not None and isinstance(value, (str, int, float, bool)):
        output[prefix] = value


def _collect_metrics(stage_result: Mapping[str, Any]) -> dict[str, Any]:
    """Extract comparable training, predictive, and backtest metrics."""
    metrics: dict[str, Any] = {}
    train_result = stage_result.get("train", {})
    if isinstance(train_result, Mapping):
        _flatten_scalars(train_result.get("best_val_metrics", {}), "train.val", metrics)
        _flatten_scalars(train_result.get("best_metric"), "train.best_metric", metrics)

    eval_result = stage_result.get("eval", {})
    if isinstance(eval_result, Mapping):
        for group in (
            "error_metrics",
            "factor_metrics",
            "backtest_metrics",
            "diagnostic_metrics",
        ):
            _flatten_scalars(eval_result.get(group, {}), group, metrics)
    return metrics


def _load_materialized_config(run: AblationRun) -> dict[str, Any]:
    config_path = run.resolved_config_file
    if config_path is None:
        raise ValueError(f"Ablation run {run.run_id} has no resolved config path.")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Resolved config for run {run.run_id} must be a mapping.")
    validate_contract(payload)
    validate_config(payload, source=config_path)
    return payload


def _run_one(
    run: AblationRun,
    *,
    runtime_device: str | None = None,
) -> dict[str, Any]:
    """Execute one materialized config through the repository pipeline."""
    config = _load_materialized_config(run)
    if runtime_device is not None:
        runtime = config.get("runtime", {})
        if not isinstance(runtime, Mapping):
            runtime = {}
        else:
            runtime = dict(runtime)
        runtime["device"] = runtime_device
        config["runtime"] = runtime
        runtime["config_digest"] = compute_config_digest(config)
        runtime["contract_digest"] = compute_contract_digest(config)
    stage = str(config.get("runtime", {}).get("stage", "pipeline")).strip().lower()
    if stage != "pipeline":
        raise ValueError(
            "Ablation pipeline execution requires runtime.stage='pipeline'; "
            f"run {run.run_id} declares {stage!r}."
        )

    ctx = build_run_context(config)
    actual_digests = {
        "manifest_config_digest": run.config_digest,
        "manifest_contract_digest": run.contract_digest,
        "config_digest": config.get("runtime", {}).get("config_digest"),
        "contract_digest": config.get("runtime", {}).get("contract_digest"),
        "dataset_profile": config.get("dataset", {}).get("profile", "default"),
        "comparison_group": config.get("contract", {}).get("comparison_group"),
    }
    try:
        if actual_digests["contract_digest"] != run.contract_digest:
            raise ValueError(
                "The ablation run's data contract has changed. Materialize the plan again "
                "before running it with this version."
            )
        stage_result = run_stage("pipeline", ctx)
    except Exception as error:  # noqa: BLE001 - executor persists the failure
        return {
            "status": "failed",
            "run_id": run.run_id,
            "label": run.label,
            "run_dir": str(ctx.paths.run_dir),
            "config_path": str(run.resolved_config_file),
            **actual_digests,
            "error": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc()[-12000:],
            },
            "artifacts": {
                "run_log": str(ctx.paths.logs_dir / "run.log"),
                "pipeline_summary": str(ctx.paths.manifests_dir / "pipeline_summary.json"),
            },
        }

    stage_status = {
        name: value.get("status")
        for name, value in stage_result.items()
        if isinstance(value, Mapping) and "status" in value
    }
    run_status = (
        "skipped"
        if any(stage_status.get(name) == "skipped" for name in ("train", "eval"))
        else "succeeded"
    )
    return {
        "status": run_status,
        "run_id": run.run_id,
        "label": run.label,
        "run_dir": str(ctx.paths.run_dir),
        "config_path": str(run.resolved_config_file),
        **actual_digests,
        "metrics": _collect_metrics(stage_result),
        "stage_status": stage_status,
        "artifacts": {
            "pipeline_summary": str(ctx.paths.manifests_dir / "pipeline_summary.json"),
            "train_metrics": str(ctx.paths.metrics_dir / "train_metrics.json"),
            "eval_metrics": str(ctx.paths.metrics_dir / "eval_metrics.json"),
            "backtest_metrics": str(ctx.paths.metrics_dir / "backtest_metrics.json"),
        },
    }


def build_comparison(
    manifest: AblationManifest,
    report: AblationExecutionReport,
) -> dict[str, Any]:
    """Build a stable, row-oriented comparison payload from an execution report."""
    rows: list[dict[str, Any]] = []
    for record, run in zip(report.runs, manifest.runs, strict=True):
        row: dict[str, Any] = {
            "run_id": record.run_id,
            "label": record.label,
            "status": record.status,
            "attempts": record.attempts,
            "assignments": _json_safe(run.assignments),
        }
        if record.result:
            row["run_dir"] = record.result.get("run_dir")
            row["config_path"] = record.result.get("config_path")
            for identity_name in (
                "manifest_config_digest",
                "manifest_contract_digest",
                "config_digest",
                "contract_digest",
                "dataset_profile",
                "comparison_group",
            ):
                if identity_name in record.result:
                    row[identity_name] = record.result[identity_name]
            row["metrics"] = _json_safe(record.result.get("metrics", {}))
            row["stage_status"] = _json_safe(record.result.get("stage_status", {}))
        else:
            row["metrics"] = {}
            row["stage_status"] = {}
        if record.error:
            row["error"] = _json_safe(record.error)
        rows.append(row)

    return {
        "schema_version": "1",
        "manifest_path": report.manifest_path,
        "execution_path": report.state_path,
        "plan_digest": report.plan_digest,
        "status": report.status,
        "rows": rows,
    }


def _csv_rows(comparison: Mapping[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    columns: set[str] = set()
    for source in comparison.get("rows", []):
        if not isinstance(source, Mapping):
            continue
        row: dict[str, Any] = {}
        for key in (
            "run_id",
            "label",
            "status",
            "attempts",
            "run_dir",
            "config_path",
            "manifest_config_digest",
            "manifest_contract_digest",
            "config_digest",
            "contract_digest",
            "dataset_profile",
            "comparison_group",
        ):
            if key in source:
                row[key] = source[key]
        for prefix in ("assignments", "metrics", "stage_status"):
            _flatten_scalars(source.get(prefix, {}), prefix, row)
        if source.get("error"):
            row["error"] = json.dumps(source["error"], ensure_ascii=False, sort_keys=True)
        columns.update(row)
        rows.append(row)
    ordered = [
        key
        for key in (
            "run_id",
            "label",
            "status",
            "attempts",
            "run_dir",
            "config_path",
            "manifest_config_digest",
            "manifest_contract_digest",
            "config_digest",
            "contract_digest",
        )
        if key in columns
    ]
    ordered.extend(sorted(columns - set(ordered)))
    return ordered, rows


_CONCURRENT_WRITABLE_OUTPUT_KEYS = frozenset(
    {
        "dataset_path",
        "feature_panel_path",
        "feature_mapping_path",
        "report_path",
        "pipeline_report_path",
        "quality_report_path",
        "lob_dataset_path",
        "lob_sidecar_path",
    }
)


def _validate_concurrent_output_paths(manifest: AblationManifest) -> None:
    """Reject concurrent plans whose data-stage outputs share a path."""
    owners: dict[tuple[str, str], list[str]] = {}
    for run in manifest.runs:
        outputs = run.resolved_config.get("outputs", {})
        if not isinstance(outputs, Mapping):
            continue
        for key in _CONCURRENT_WRITABLE_OUTPUT_KEYS:
            value = outputs.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            normalized = str(Path(value).expanduser())
            owners.setdefault((key, normalized), []).append(run.run_id)
    collisions = {key: run_ids for key, run_ids in owners.items() if len(run_ids) > 1}
    if collisions:
        details = "; ".join(
            f"outputs.{key}={path!r} ({', '.join(run_ids)})"
            for (key, path), run_ids in sorted(collisions.items())
        )
        raise ValueError(
            "Concurrent ablation requires run-isolated writable outputs; "
            f"shared paths detected: {details}"
        )


DEFAULT_TABLE_METRIC_PATTERNS = (
    "factor_metrics.ic_mean",
    "factor_metrics.ic_ir",
    "factor_metrics.rankic_mean",
    "factor_metrics.rankic_ir",
    "backtest_metrics.top_annualized_excess_return",
    "backtest_metrics.top_sharpe",
    "backtest_metrics.top_information_ratio",
    "backtest_metrics.top_max_drawdown",
)

_TABLE_METRIC_LABELS = {
    "factor_metrics.ic_mean": "IC",
    "factor_metrics.ic_ir": "ICIR",
    "factor_metrics.rankic_mean": "RankIC",
    "factor_metrics.rankic_ir": "RankICIR",
    "backtest_metrics.top_annualized_excess_return": "ARR",
    "backtest_metrics.top_sharpe": "Sharpe",
    "backtest_metrics.top_information_ratio": "IR",
    "backtest_metrics.top_max_drawdown": "MDD",
}


def _latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def _latex_metric_value(value: Any) -> str:
    if value is None:
        return "--"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return f"{value:.6g}"
    return _latex_escape(value)


def _select_table_metrics(
    metrics_by_row: list[Mapping[str, Any]],
    patterns: tuple[str, ...] | None,
    *,
    split: str = "test",
) -> list[str]:
    available = {str(key) for row in metrics_by_row for key in row}
    selected: list[str] = []
    for pattern in patterns or DEFAULT_TABLE_METRIC_PATTERNS:
        matches: list[str] = []
        for key in sorted(available):
            if key == pattern or key.startswith(f"{pattern}/"):
                matches.append(key)
                continue
            group, separator, metric = pattern.partition(".")
            if not separator or not key.startswith(f"{group}."):
                continue
            remainder = key[len(group) + 1 :]
            key_split, separator, key_metric = remainder.partition(".")
            if (
                separator
                and key_split == split
                and (key_metric == metric or key_metric.startswith(f"{metric}/"))
            ):
                matches.append(key)
        for key in matches:
            if key not in selected:
                selected.append(key)
    return selected


def _metric_label(name: str) -> str:
    for prefix, label in _TABLE_METRIC_LABELS.items():
        if name == prefix or name.startswith(f"{prefix}/"):
            suffix = name[len(prefix) :]
            return f"{label} ({suffix[1:]})" if suffix else label
        group, separator, metric = prefix.partition(".")
        if separator and name.startswith(f"{group}."):
            remainder = name[len(group) + 1 :]
            key_split, separator, key_metric = remainder.partition(".")
            if separator and (key_metric == metric or key_metric.startswith(f"{metric}/")):
                suffix = key_metric[len(metric) :]
                suffix = f"{key_split}{suffix}"
                return f"{label} ({suffix})"
    return name


def render_latex_comparison(
    comparison: Mapping[str, Any],
    *,
    caption: str = "Ablation comparison",
    metric_patterns: tuple[str, ...] | None = None,
) -> str:
    """Render a selected, compact booktabs table from comparison rows."""
    metric_rows = [
        source.get("metrics", {})
        for source in comparison.get("rows", [])
        if isinstance(source, Mapping) and isinstance(source.get("metrics", {}), Mapping)
    ]
    ordered_metrics = _select_table_metrics(metric_rows, metric_patterns, split="test")
    columns = "l" + "r" * len(ordered_metrics)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        "Run"
        + (
            " & " + " & ".join(_latex_escape(_metric_label(name)) for name in ordered_metrics)
            if ordered_metrics
            else ""
        )
        + r" \\",
        r"\midrule",
    ]
    for source in comparison.get("rows", []):
        if not isinstance(source, Mapping):
            continue
        metrics = source.get("metrics", {})
        if not isinstance(metrics, Mapping):
            metrics = {}
        cells = [_latex_escape(source.get("label", source.get("run_id", "--")))]
        cells.extend(_latex_metric_value(metrics.get(name)) for name in ordered_metrics)
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\smallskip",
            r"\footnotesize Generated from the materialized ablation execution report.",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def write_comparison(
    comparison: Mapping[str, Any],
    *,
    json_path: str | Path,
    csv_path: str | Path,
    tex_path: str | Path,
    tex_caption: str = "Ablation comparison",
    table_metric_patterns: tuple[str, ...] | None = None,
) -> tuple[Path, Path, Path]:
    """Write JSON, flat CSV, and directly usable LaTeX comparison artifacts."""
    json_output = Path(json_path)
    csv_output = Path(csv_path)
    tex_output = Path(tex_path)
    for output in (json_output, csv_output, tex_output):
        output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    fieldnames, rows = _csv_rows(comparison)
    with csv_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tex_output.write_text(
        render_latex_comparison(
            comparison,
            caption=tex_caption,
            metric_patterns=table_metric_patterns,
        ),
        encoding="utf-8",
    )
    return json_output, csv_output, tex_output


def run_ablation_manifest(
    manifest_path: str | Path,
    *,
    state_path: str | Path | None = None,
    resume: bool = True,
    fail_fast: bool = False,
    comparison_json: str | Path | None = None,
    comparison_csv: str | Path | None = None,
    comparison_tex: str | Path | None = None,
    tex_caption: str = "Ablation comparison",
    table_metric_patterns: tuple[str, ...] | None = None,
    devices: str | Sequence[str] | None = None,
    max_workers: int | None = None,
) -> AblationExecutionReport:
    """Run materialized configs serially or with an explicit device pool."""
    if devices is None and max_workers is not None:
        raise ValueError("max_workers requires an explicit devices pool.")
    executor = AblationExecutor(manifest_path, state_path=state_path)
    if devices is None:
        report = executor.execute(_run_one, resume=resume, fail_fast=fail_fast)
    else:
        _validate_concurrent_output_paths(executor.manifest)
        from .ablation_scheduler import AblationDeviceScheduler

        scheduler = AblationDeviceScheduler(manifest_path, devices)
        report = executor.execute_concurrent(
            scheduler.run,
            max_workers=max_workers or len(scheduler.slots),
            resume=resume,
            fail_fast=fail_fast,
        )
    comparison = build_comparison(executor.manifest, report)
    output_dir = Path(report.manifest_path).resolve().parent
    write_comparison(
        comparison,
        json_path=comparison_json or output_dir / "comparison.json",
        csv_path=comparison_csv or output_dir / "comparison.csv",
        tex_path=comparison_tex or output_dir / "comparison.tex",
        tex_caption=tex_caption,
        table_metric_patterns=table_metric_patterns,
    )
    return report


__all__ = [
    "build_comparison",
    "render_latex_comparison",
    "run_ablation_manifest",
    "write_comparison",
]
