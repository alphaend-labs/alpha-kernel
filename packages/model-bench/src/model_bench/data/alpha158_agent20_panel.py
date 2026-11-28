"""Merge pre-built Alpha158 and Agent-20 panels for experiment C (178-dim features)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.config_tree import config_root_path

from .agent20_panel import (
    _assert_labels_unchanged,
    _assert_split_unchanged,
    _assert_unique_keys,
    _missing_ratio_stats,
    _normalize_panel_keys,
)
from .config import load_config, validate_data_config
from .dataset import build_window_dataset
from .io import load_json, load_parquet, save_json, save_parquet
from .schemas import LABEL_COLS, SPLIT_COL, validate_feature_panel

ALPHA_COL_COUNT = 158
AGENT_COL_COUNT = 20
DEFAULT_MAX_MISSING_RATIO = 0.05


def standard_alpha_cols() -> list[str]:
    """Return canonical Alpha158 column names."""
    return [f"alpha_{i:03d}" for i in range(1, ALPHA_COL_COUNT + 1)]


def standard_agent_cols() -> list[str]:
    """Return canonical Agent-20 column names."""
    return [f"agent_{i:03d}" for i in range(1, AGENT_COL_COUNT + 1)]


def standard_feature_cols() -> list[str]:
    """Return the fixed 178-dim feature order: alpha first, then agent."""
    return standard_alpha_cols() + standard_agent_cols()


def merge_alpha158_agent20_panels(
    alpha_panel: pd.DataFrame,
    agent_panel: pd.DataFrame,
    *,
    alpha_cols: list[str] | None = None,
    agent_cols: list[str] | None = None,
    max_missing_ratio: float = DEFAULT_MAX_MISSING_RATIO,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Left-join preprocessed Agent-20 columns onto the Alpha158 mother panel."""
    alpha_cols = list(alpha_cols or standard_alpha_cols())
    agent_cols = list(agent_cols or standard_agent_cols())
    feature_cols = alpha_cols + agent_cols

    alpha = _normalize_panel_keys(alpha_panel, alpha_cols)
    agent = _normalize_panel_keys(agent_panel, agent_cols)

    _validate_alpha_panel(alpha, alpha_cols)
    _validate_agent_panel(agent, agent_cols)
    _assert_unique_keys(alpha, "alpha158")
    _assert_unique_keys(agent, "agent20")

    joined = alpha.merge(
        agent[["datetime", "instrument", *agent_cols]],
        on=["datetime", "instrument"],
        how="left",
        validate="one_to_one",
    )

    if len(joined) != len(alpha):
        raise ValueError(
            f"Join changed row count: alpha={len(alpha)}, joined={len(joined)}. "
            "Expected a strict left join that preserves alpha panel rows."
        )

    _assert_labels_unchanged(alpha, joined)
    _assert_split_unchanged(alpha, joined)

    missing_stats = _missing_ratio_stats(joined, agent_cols)
    if missing_stats["max_missing_ratio"] > max_missing_ratio:
        raise ValueError(
            "Agent factor missing ratio exceeds threshold "
            f"{max_missing_ratio:.2%}: {missing_stats['max_missing_ratio']:.2%}."
        )

    stats = {
        "alpha_rows": int(len(alpha)),
        "agent_rows": int(len(agent)),
        "joined_rows": int(len(joined)),
        "alpha_cols": len(alpha_cols),
        "agent_cols": len(agent_cols),
        "feature_cols": len(feature_cols),
        "missing": missing_stats,
        "key_overlap": _key_overlap_stats(alpha, agent),
    }
    return joined, stats


def finalize_merged_panel(
    joined_df: pd.DataFrame,
    feature_cols: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate merged panel without re-preprocessing alpha or agent features."""
    work = joined_df.copy()
    work[feature_cols] = work[feature_cols].replace([np.inf, -np.inf], np.nan)

    label_cols = list(config.get("labels", {}).get("label_cols", LABEL_COLS))
    validate_feature_panel(work, feature_cols=feature_cols, label_cols=label_cols)

    residual_missing = int(work[feature_cols].isna().sum().sum())
    if residual_missing > 0:
        raise ValueError(
            f"Merged panel still contains {residual_missing} NaN values in feature columns. "
            "Both source panels should already be preprocessed."
        )

    residual_inf = int(np.isinf(work[feature_cols].to_numpy(dtype=float)).sum())
    if residual_inf > 0:
        raise ValueError(
            f"Merged panel still contains {residual_inf} inf values in feature columns."
        )

    stats = {
        "preprocess_skipped": True,
        "residual_missing": residual_missing,
        "residual_inf": residual_inf,
        "num_features": len(feature_cols),
        "panel_shape": list(work.shape),
    }
    return work, stats


def load_combined_feature_mapping(
    alpha_mapping_path: str | Path,
    agent_mapping_path: str | Path,
    *,
    feature_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Combine Alpha158 and Agent-20 feature mappings into one ordered dict."""
    feature_cols = list(feature_cols or standard_feature_cols())
    alpha_cols = standard_alpha_cols()
    agent_cols = standard_agent_cols()

    alpha_mapping = load_json(str(alpha_mapping_path))
    agent_mapping = load_json(str(agent_mapping_path))

    combined: dict[str, Any] = {}
    for col in feature_cols:
        if col in alpha_cols:
            combined[col] = alpha_mapping.get(col, col)
        elif col in agent_cols:
            combined[col] = agent_mapping.get(col, col)
        else:
            combined[col] = col
    return combined


def build_alpha158_agent20_dataset(
    config: dict[str, Any],
    feature_cols: list[str],
) -> dict[str, Any]:
    """Build the lookback npz dataset from the merged 178-dim feature panel."""
    work = dict(config)
    work_features = dict(work.get("features", {}))
    work_features["feature_cols"] = feature_cols
    work["features"] = work_features

    dataset = build_window_dataset(work)

    x = dataset["X"]
    expected_feat = len(feature_cols)
    if x.ndim != 3 or x.shape[-1] != expected_feat:
        raise ValueError(
            f"Dataset feature dimension mismatch: expected {expected_feat}, "
            f"got {x.shape[-1] if x.ndim == 3 else 'invalid'}."
        )

    feature_names = [str(col) for col in dataset.get("feature_cols", [])]
    if feature_names != feature_cols:
        raise ValueError(
            "Dataset feature_cols order does not match expected order. "
            f"expected={feature_cols[:3]}..., got={feature_names[:3]}..."
        )

    return dataset


def run_alpha158_agent20_pipeline(
    config_path: str,
    *,
    alpha_panel_path: str | Path | None = None,
    agent_panel_path: str | Path | None = None,
    alpha_mapping_path: str | Path | None = None,
    agent_mapping_path: str | Path | None = None,
    skip_npz: bool = False,
    max_missing_ratio: float = DEFAULT_MAX_MISSING_RATIO,
) -> dict[str, Any]:
    """End-to-end experiment C build: merge panels -> validate -> optional npz."""
    config = load_config(config_path)
    validate_data_config(config)

    merge_cfg = config.get("alpha158_agent20", {})
    alpha_path = alpha_panel_path or merge_cfg.get("alpha_panel_path")
    agent_path = agent_panel_path or merge_cfg.get("agent_panel_path")
    alpha_map_path = alpha_mapping_path or merge_cfg.get("alpha_mapping_path")
    agent_map_path = agent_mapping_path or merge_cfg.get("agent_mapping_path")

    if not alpha_path:
        raise ValueError(
            "Missing alpha panel path. Pass --alpha-panel or set alpha158_agent20.alpha_panel_path."
        )
    if not agent_path:
        raise ValueError(
            "Missing agent panel path. Pass --agent-panel or set alpha158_agent20.agent_panel_path."
        )

    feature_cols = list(config.get("features", {}).get("feature_cols") or standard_feature_cols())
    alpha_cols = [col for col in feature_cols if col.startswith("alpha_")]
    agent_cols = [col for col in feature_cols if col.startswith("agent_")]

    alpha_df = load_parquet(str(alpha_path))
    agent_df = load_parquet(str(agent_path))
    joined_df, join_stats = merge_alpha158_agent20_panels(
        alpha_df,
        agent_df,
        alpha_cols=alpha_cols,
        agent_cols=agent_cols,
        max_missing_ratio=max_missing_ratio,
    )
    panel_df, panel_stats = finalize_merged_panel(joined_df, feature_cols, config)

    outputs_cfg = config["outputs"]
    save_parquet(panel_df, outputs_cfg["feature_panel_path"])

    if alpha_map_path and agent_map_path:
        combined_mapping = load_combined_feature_mapping(
            alpha_map_path,
            agent_map_path,
            feature_cols=feature_cols,
        )
    else:
        combined_mapping = {col: col for col in feature_cols}
    save_json(combined_mapping, outputs_cfg["feature_mapping_path"])

    summary: dict[str, Any] = {
        "config_path": config_path,
        "alpha_panel_path": str(Path(alpha_path).resolve()),
        "agent_panel_path": str(Path(agent_path).resolve()),
        "feature_cols": feature_cols,
        "join": join_stats,
        "panel": panel_stats,
        "outputs": {
            "feature_panel_path": outputs_cfg["feature_panel_path"],
            "feature_mapping_path": outputs_cfg["feature_mapping_path"],
            "dataset_path": outputs_cfg["dataset_path"],
        },
    }

    if not skip_npz:
        dataset = build_alpha158_agent20_dataset(config, feature_cols)
        summary["dataset_shapes"] = {
            "X": list(dataset["X"].shape),
            "y": list(dataset["y"].shape),
        }
        summary["dataset_path"] = outputs_cfg["dataset_path"]
    else:
        summary["dataset_skipped"] = True

    report_path = _pipeline_report_path(config)
    save_json(summary, report_path)
    summary["report_path"] = report_path
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge Alpha158 + Agent-20 CSI300 portfolio_v1 panels and build npz dataset.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Data config YAML path (the agent20 configs live in the internal overlay).",
    )
    parser.add_argument(
        "--alpha-panel",
        type=str,
        default=None,
        help="Existing Alpha158 portfolio_v1 feature panel parquet path.",
    )
    parser.add_argument(
        "--agent-panel",
        type=str,
        default=None,
        help="Existing Agent-20 portfolio_v1 feature panel parquet path.",
    )
    parser.add_argument(
        "--alpha-mapping",
        type=str,
        default=None,
        help="Optional Alpha158 feature mapping JSON path.",
    )
    parser.add_argument(
        "--agent-mapping",
        type=str,
        default=None,
        help="Optional Agent-20 feature mapping JSON path.",
    )
    parser.add_argument(
        "--skip-npz",
        action="store_true",
        help="Only build the merged feature panel parquet; skip lookback npz export.",
    )
    parser.add_argument(
        "--max-missing-ratio",
        type=float,
        default=DEFAULT_MAX_MISSING_RATIO,
        help="Maximum allowed missing ratio per agent column after join.",
    )
    return parser


def main() -> None:
    """CLI entrypoint for ``python scripts/build_alpha158_agent20_panel.py``."""
    args = _build_arg_parser().parse_args()
    config = load_config(args.config)
    merge_cfg = config.get("alpha158_agent20", {})

    summary = run_alpha158_agent20_pipeline(
        args.config,
        alpha_panel_path=args.alpha_panel or merge_cfg.get("alpha_panel_path"),
        agent_panel_path=args.agent_panel or merge_cfg.get("agent_panel_path"),
        alpha_mapping_path=args.alpha_mapping or merge_cfg.get("alpha_mapping_path"),
        agent_mapping_path=args.agent_mapping or merge_cfg.get("agent_mapping_path"),
        skip_npz=args.skip_npz,
        max_missing_ratio=args.max_missing_ratio,
    )

    print("Alpha158 + Agent-20 merge pipeline completed.")
    print(f"Feature panel: {summary['outputs']['feature_panel_path']}")
    if summary.get("dataset_skipped"):
        print("NPZ export skipped (--skip-npz).")
    else:
        print(f"Dataset npz:   {summary['dataset_path']}")
        print(f"X shape:       {summary['dataset_shapes']['X']}")
    print(f"Report:        {summary['report_path']}")


def _validate_alpha_panel(df: pd.DataFrame, alpha_cols: list[str]) -> None:
    missing = [col for col in alpha_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Alpha158 panel missing columns: {missing[:5]}")
    for col in (*("datetime", "instrument", "close", SPLIT_COL), *LABEL_COLS):
        if col not in df.columns:
            raise ValueError(f"Alpha158 panel missing required column: {col!r}")


def _validate_agent_panel(df: pd.DataFrame, agent_cols: list[str]) -> None:
    missing = [col for col in agent_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Agent-20 panel missing columns: {missing[:5]}")


def _key_overlap_stats(alpha: pd.DataFrame, agent: pd.DataFrame) -> dict[str, Any]:
    alpha_keys = alpha[["datetime", "instrument"]].drop_duplicates()
    agent_keys = agent[["datetime", "instrument"]].drop_duplicates()
    matched = alpha_keys.merge(
        agent_keys,
        on=["datetime", "instrument"],
        how="inner",
    )
    return {
        "alpha_key_rows": int(len(alpha_keys)),
        "agent_key_rows": int(len(agent_keys)),
        "matched_key_rows": int(len(matched)),
        "alpha_key_match_ratio": float(len(matched) / max(len(alpha_keys), 1)),
    }


def _pipeline_report_path(config: dict[str, Any]) -> str:
    outputs = config.get("outputs", {})
    explicit = outputs.get("pipeline_report_path")
    if explicit:
        return str(explicit)
    paths = config.get("paths", {})
    report_dir = Path(
        str(paths["report_dir"])
        if "report_dir" in paths
        else config_root_path(config, "reports", what="paths.report_dir")
    )
    market = str(config.get("data", {}).get("market", "unknown"))
    return str(report_dir / f"alpha158_agent20_pipeline_report_{market}.json")


__all__ = [
    "build_alpha158_agent20_dataset",
    "finalize_merged_panel",
    "load_combined_feature_mapping",
    "merge_alpha158_agent20_panels",
    "run_alpha158_agent20_pipeline",
    "standard_agent_cols",
    "standard_alpha_cols",
    "standard_feature_cols",
]
