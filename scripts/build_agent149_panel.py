#!/usr/bin/env python3
"""Assemble Agent-149 panels from reference_compare outputs and build training NPZ."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "packages" / "model-bench" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from factor_kernel.config_tree import ConfigRootError, config_root_path  # noqa: E402
from model_bench.data.agent20_panel import run_agent20_pipeline  # noqa: E402
from model_bench.data.config import load_config, validate_data_config  # noqa: E402
from model_bench.data.dataset import build_window_dataset  # noqa: E402
from model_bench.data.io import save_parquet  # noqa: E402

MOTHER_PANEL_PARTS = ("features", "alpha158_csi300_portfolio_v1.parquet")
DEFAULT_MOTHER_START = "2020-01-01"


def _resolve_reference_compare_run(config: dict) -> Path:
    agent_cfg = config.get("agent20", {})
    run_dir = agent_cfg.get("reference_compare_run_dir")
    if not run_dir:
        raise ValueError(
            "Missing agent20.reference_compare_run_dir in config. "
            "Set the reference_compare run directory that contains factor panels."
        )
    path = Path(str(run_dir))
    if not path.is_dir():
        raise ValueError(f"reference_compare run directory does not exist: {path}")
    return path


def export_success_factor_csv(run_dir: Path, output_csv: Path) -> pd.DataFrame:
    """Export successful factors from reference_compare performance report."""
    perf_path = run_dir / "metrics/factor_performance_by_factor.csv"
    if not perf_path.is_file():
        raise ValueError(f"Missing performance report: {perf_path}")

    perf = pd.read_csv(perf_path)
    ok = perf[perf["support_status"] == "success"].copy()
    if ok.empty:
        raise ValueError(f"No successful factors found in {perf_path}")

    ok = ok.sort_values("factor_id").reset_index(drop=True)
    out = ok[["factor_name", "expression"]].rename(columns={"expression": "factor_expression"})
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"Exported {len(out)} factors -> {output_csv}")
    return ok


def build_wide_agent_panel(success_df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Pivot per-factor reference_compare panels into agent_001..agent_N wide format."""
    long_frames: list[pd.DataFrame] = []
    for index, row in enumerate(success_df.itertuples(index=False), start=1):
        panel_path = Path(str(row.factor_panel_path))
        if not panel_path.is_file():
            raise ValueError(f"Missing factor panel for {row.factor_id}: {panel_path}")

        col = f"agent_{index:03d}"
        part = pd.read_parquet(panel_path)[["datetime", "instrument", "factor_value"]]
        part["agent_col"] = col
        part = part.rename(columns={"factor_value": "value"})
        long_frames.append(part[["datetime", "instrument", "agent_col", "value"]])

    if not long_frames:
        raise ValueError("No factor panels were assembled.")

    long_df = pd.concat(long_frames, ignore_index=True)
    long_df["datetime"] = pd.to_datetime(long_df["datetime"])
    long_df["instrument"] = long_df["instrument"].astype(str).str.strip()

    duplicated = long_df.duplicated(subset=["datetime", "instrument", "agent_col"], keep=False)
    if duplicated.any():
        raise ValueError(f"Assembled long panel has duplicate keys: {int(duplicated.sum())} rows.")

    wide = long_df.pivot(index=["datetime", "instrument"], columns="agent_col", values="value")
    wide = wide.reset_index().sort_values(["datetime", "instrument"]).reset_index(drop=True)
    wide.columns.name = None

    agent_cols = [f"agent_{i:03d}" for i in range(1, len(long_frames) + 1)]
    missing_cols = [col for col in agent_cols if col not in wide.columns]
    if missing_cols:
        raise ValueError(f"Assembled wide panel missing columns: {missing_cols[:5]}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_parquet(wide, str(output_path))
    print(f"Assembled wide panel: shape={wide.shape} -> {output_path}")
    return wide


def resolve_mother_panel_paths(config: dict) -> tuple[Path | None, Path]:
    """Return ``(full CSI300 mother panel, the mother panel this run reads)``.

    The full panel lives under the data root; a config may point ``agent20.mother_panel_path`` at
    a filtered copy, which is then rebuilt from the full panel when that one exists. With an
    explicit path and no data root there is no full panel to rebuild from, so the explicit file is
    used as is instead of failing on the missing root.
    """
    explicit = config.get("agent20", {}).get("mother_panel_path")
    try:
        full = Path(config_root_path(config, *MOTHER_PANEL_PARTS, what="agent20.mother_panel_path"))
    except ConfigRootError:
        if explicit is None:
            raise
        full = None
    return full, Path(str(explicit)) if explicit is not None else full


def build_filtered_mother_panel(
    mother_panel_path: Path,
    output_path: Path,
    *,
    start_time: str,
) -> pd.DataFrame:
    """Restrict mother panel to the same calendar range as reference_compare panels."""
    mother = pd.read_parquet(mother_panel_path)
    mother["datetime"] = pd.to_datetime(mother["datetime"])
    filtered = mother[mother["datetime"] >= pd.Timestamp(start_time)].copy()
    filtered = filtered.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_parquet(filtered, str(output_path))
    print(
        "Filtered mother panel: "
        f"{len(mother)} -> {len(filtered)} rows, start={start_time} -> {output_path}"
    )
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Agent-149 feature panel and NPZ from reference_compare outputs.",
    )
    # The agent149 data config binds internal factor libraries, so it is not shipped here.
    parser.add_argument("--config", required=True)
    parser.add_argument("--mother-start", default=DEFAULT_MOTHER_START)
    parser.add_argument(
        "--skip-assembly",
        action="store_true",
        help="Reuse the existing factor CSV and raw wide panel.",
    )
    parser.add_argument(
        "--skip-npz",
        action="store_true",
        help="Only build the feature panel parquet; skip lookback npz export.",
    )
    parser.add_argument(
        "--build-cross-section",
        metavar="CONFIG",
        default=None,
        help="Also build the cross-section lookback npz dataset from this data config.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    agent_cfg = config.get("agent20", {})
    run_dir = _resolve_reference_compare_run(config)

    factors_csv = Path(str(agent_cfg["factors_csv"]))
    raw_panel_path = Path(str(agent_cfg["raw_panel_path"]))
    full_mother_path, mother_panel_path = resolve_mother_panel_paths(config)

    if args.skip_assembly:
        if not factors_csv.is_file():
            raise ValueError(f"Missing factors CSV: {factors_csv}")
        if not raw_panel_path.is_file():
            raise ValueError(f"Missing raw wide panel: {raw_panel_path}")
        success_df = pd.read_csv(factors_csv)
        print(f"Reusing assembled artifacts: factors={len(success_df)}, raw={raw_panel_path}")
    else:
        success_df = export_success_factor_csv(run_dir, factors_csv)
        build_wide_agent_panel(success_df, raw_panel_path)

    if (
        full_mother_path is not None
        and full_mother_path.is_file()
        and mother_panel_path != full_mother_path
    ):
        build_filtered_mother_panel(
            full_mother_path,
            mother_panel_path,
            start_time=args.mother_start,
        )
    elif not mother_panel_path.is_file():
        raise ValueError(f"Mother panel does not exist: {mother_panel_path}")

    summary = run_agent20_pipeline(
        args.config,
        factors_csv=factors_csv,
        mother_panel_path=mother_panel_path,
        raw_agent_panel_path=raw_panel_path,
        skip_qlib_compute=True,
        skip_npz=args.skip_npz,
        max_missing_ratio=float(agent_cfg.get("max_missing_ratio", 0.05)),
    )

    print("Agent-149 pipeline completed.")
    print(f"Feature panel: {summary['outputs']['feature_panel_path']}")
    if summary.get("dataset_skipped"):
        print("NPZ export skipped (--skip-npz).")
    else:
        print(f"Dataset npz:   {summary['dataset_path']}")
        print(f"X shape:       {summary['dataset_shapes']['X']}")
    print(f"Report:        {summary['report_path']}")

    if args.build_cross_section:
        cross_config = load_config(str(args.build_cross_section))
        validate_data_config(cross_config)
        cross_dataset = build_window_dataset(cross_config)
        print("Cross-section dataset completed.")
        print(f"Dataset npz:   {cross_config['outputs']['dataset_path']}")
        print(f"X shape:       {list(cross_dataset['X'].shape)}")


if __name__ == "__main__":
    main()
