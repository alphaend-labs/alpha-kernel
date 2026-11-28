"""Report writers for factor performance comparison artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..specs import FactorPerformanceRecord
from .performance import (
    build_factor_performance_frame,
    compute_metric_correlation_summary,
)


def write_factor_performance_report(
    records: list[FactorPerformanceRecord | dict[str, Any]],
    output_dir: str | Path,
    *,
    correlation_group_cols: list[str] | None = None,
    performance_filename: str = "factor_performance_by_factor.csv",
    correlation_filename: str = "factor_metric_correlation_summary.csv",
) -> dict[str, str]:
    """Write stable wide performance and correlation summary artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    performance_df = build_factor_performance_frame(records)
    performance_path = out_dir / performance_filename
    performance_df.to_csv(performance_path, index=False)

    correlation_df = compute_metric_correlation_summary(
        performance_df,
        group_cols=correlation_group_cols,
    )
    correlation_path = out_dir / correlation_filename
    correlation_df.to_csv(correlation_path, index=False)

    manifest = {
        "performance_path": str(performance_path),
        "correlation_path": str(correlation_path),
        "num_records": int(len(performance_df)),
        "num_correlations": int(len(correlation_df)),
        "correlation_group_cols": correlation_group_cols or [],
    }
    manifest_path = out_dir / "factor_performance_report_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "performance_path": str(performance_path),
        "correlation_path": str(correlation_path),
        "manifest_path": str(manifest_path),
    }


__all__ = ["write_factor_performance_report"]
