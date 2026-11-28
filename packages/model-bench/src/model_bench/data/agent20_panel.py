"""Build Agent-20 feature panels by joining custom Qlib factors onto a portfolio_v1 mother panel."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.config_tree import config_root_path, deep_merge, load_yaml_config

from .agent20_expr import evaluate_agent_expression
from .config import load_config, validate_data_config
from .dataset import build_window_dataset
from .io import load_parquet, save_json, save_parquet
from .preprocess import preprocess_features
from .qlib_universe import inspect_qlib_instrument_coverage
from .schemas import INDEX_COLS, LABEL_COLS, SPLIT_COL, validate_feature_panel

FACTORS_CSV_REQUIRED_COLUMNS = ("factor_name", "factor_expression")
DEFAULT_AGENT_PREFIX = "agent_"
DEFAULT_MAX_MISSING_RATIO = 0.05
MOTHER_REQUIRED_COLUMNS = (
    *INDEX_COLS,
    "close",
    SPLIT_COL,
    *LABEL_COLS,
)


def load_factor_definitions(
    csv_path: str | Path,
    *,
    agent_prefix: str = DEFAULT_AGENT_PREFIX,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Load factor expressions from CSV and assign stable ``agent_XXX`` column names."""
    path = Path(csv_path)
    if not path.is_file():
        raise ValueError(f"Factor CSV does not exist: {path}")

    factors = pd.read_csv(path)
    missing = [col for col in FACTORS_CSV_REQUIRED_COLUMNS if col not in factors.columns]
    if missing:
        raise ValueError(
            f"Factor CSV missing required columns {missing}. "
            f"Expected at least: {list(FACTORS_CSV_REQUIRED_COLUMNS)}"
        )

    factors = factors.reset_index(drop=True)
    if factors.empty:
        raise ValueError(f"Factor CSV is empty: {path}")

    expressions: list[str] = []
    seen_exprs: set[str] = set()
    for idx, row in factors.iterrows():
        expr = str(row["factor_expression"]).strip()
        if not expr:
            raise ValueError(f"Row {idx} has empty factor_expression.")
        if not _looks_like_qlib_expression(expr):
            raise ValueError(
                f"Row {idx} factor_expression does not look like valid Qlib DSL: {expr!r}. "
                "If the expression contains commas, ensure the CSV field is quoted."
            )
        if expr in seen_exprs:
            raise ValueError(f"Duplicate factor_expression at row {idx}: {expr!r}")
        seen_exprs.add(expr)
        expressions.append(expr)

    agent_cols = [f"{agent_prefix}{i:03d}" for i in range(1, len(expressions) + 1)]
    if len(set(agent_cols)) != len(agent_cols):
        raise ValueError("Generated duplicate agent column names.")

    mapping = {
        agent_cols[i]: {
            "factor_name": str(factors.iloc[i]["factor_name"]),
            "factor_expression": expressions[i],
            "source_csv_row": int(i),
        }
        for i in range(len(expressions))
    }
    meta = {
        "source_csv": str(path.resolve()),
        "num_factors": len(agent_cols),
        "agent_cols": agent_cols,
        "mapping": mapping,
    }
    return factors, agent_cols, meta


def compute_agent_factors(
    *,
    provider_uri: str,
    market: str,
    start_time: str,
    end_time: str,
    freq: str,
    region: str,
    expressions: list[str],
    agent_cols: list[str],
) -> pd.DataFrame:
    """Evaluate custom AlphaAgent-style factor expressions."""
    if len(expressions) != len(agent_cols):
        raise ValueError("expressions and agent_cols must have the same length.")

    inspect_qlib_instrument_coverage(
        provider_uri=provider_uri,
        market=market,
        end_time=end_time,
    )

    failures: list[dict[str, str]] = []
    frames: list[pd.DataFrame] = []

    for agent_col, expression in zip(agent_cols, expressions, strict=True):
        try:
            part = evaluate_agent_expression(
                expression,
                provider_uri=provider_uri,
                market=market,
                start_time=start_time,
                end_time=end_time,
                freq=freq,
                region=region,
            )
            part = part.rename(columns={"value": agent_col})
        except Exception as exc:
            failures.append(
                {
                    "agent_col": agent_col,
                    "factor_expression": expression,
                    "error": repr(exc),
                }
            )
            continue

        frames.append(part)

    if failures:
        detail = "\n".join(
            f"- {item['agent_col']}: {item['error']} ({item['factor_expression'][:80]}...)"
            for item in failures
        )
        raise RuntimeError(
            f"Failed to compute {len(failures)}/{len(agent_cols)} agent factors:\n{detail}"
        )

    merged = frames[0]
    for part in frames[1:]:
        merged = merged.merge(
            part,
            on=["datetime", "instrument"],
            how="inner",
            validate="one_to_one",
        )

    agent_cols_list = list(agent_cols)
    return _normalize_panel_keys(merged, agent_cols_list)


def join_agent_to_mother(
    mother_df: pd.DataFrame,
    agent_df: pd.DataFrame,
    agent_cols: list[str],
    *,
    max_missing_ratio: float = DEFAULT_MAX_MISSING_RATIO,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Left-join agent factors onto the portfolio_v1 mother panel without changing universe."""
    mother = _normalize_panel_keys(mother_df, [])
    agent = _normalize_panel_keys(agent_df, agent_cols)

    _validate_mother_panel(mother)
    _assert_unique_keys(mother, "mother")
    _assert_unique_keys(agent, "agent")

    joined = mother.merge(
        agent[["datetime", "instrument", *agent_cols]],
        on=["datetime", "instrument"],
        how="left",
        validate="one_to_one",
    )

    if len(joined) != len(mother):
        raise ValueError(
            f"Join changed row count: mother={len(mother)}, joined={len(joined)}. "
            "Expected a strict left join that preserves mother rows."
        )

    _assert_labels_unchanged(mother, joined)
    _assert_split_unchanged(mother, joined)

    missing_stats = _missing_ratio_stats(joined, agent_cols)
    if missing_stats["max_missing_ratio"] > max_missing_ratio:
        raise ValueError(
            "Agent factor missing ratio exceeds threshold "
            f"{max_missing_ratio:.2%}: {missing_stats['max_missing_ratio']:.2%}. "
            "Check instrument format and Qlib market alignment."
        )

    overlap = _coverage_stats(mother, agent, agent_cols)
    stats = {
        "mother_rows": int(len(mother)),
        "joined_rows": int(len(joined)),
        "agent_rows": int(len(agent)),
        "missing": missing_stats,
        "coverage": overlap,
    }
    return joined, stats


def finalize_agent20_panel(
    joined_df: pd.DataFrame,
    agent_cols: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preprocess agent columns, drop alpha features, and validate the final panel."""
    work = joined_df.copy()
    alpha_cols = [col for col in work.columns if str(col).startswith("alpha_")]
    if alpha_cols:
        work = work.drop(columns=alpha_cols)

    work[agent_cols] = work[agent_cols].replace([np.inf, -np.inf], np.nan)
    processed, preprocess_stats = preprocess_features(work, feature_cols=agent_cols, config=config)

    label_cols = list(config.get("labels", {}).get("label_cols", LABEL_COLS))
    validate_feature_panel(processed, feature_cols=agent_cols, label_cols=label_cols)

    residual_missing = int(processed[agent_cols].isna().sum().sum())
    if residual_missing > 0:
        raise ValueError(
            f"Agent features still contain {residual_missing} NaN values after preprocessing."
        )

    residual_inf = int(np.isinf(processed[agent_cols].to_numpy(dtype=float)).sum())
    if residual_inf > 0:
        raise ValueError(
            f"Agent features still contain {residual_inf} inf values after preprocessing."
        )

    if any(str(col).startswith("alpha_") for col in processed.columns):
        raise ValueError("Final panel still contains alpha_* columns.")

    stats = {
        "dropped_alpha_columns": len(alpha_cols),
        "preprocess": preprocess_stats,
        "residual_missing": residual_missing,
        "residual_inf": residual_inf,
        "num_features": len(agent_cols),
        "panel_shape": list(processed.shape),
    }
    return processed, stats


def build_agent20_dataset(
    config: dict[str, Any],
    agent_cols: list[str],
) -> dict[str, Any]:
    """Build the lookback npz dataset from the saved Agent-20 feature panel."""
    dataset = build_window_dataset(config)

    x = dataset["X"]
    expected_feat = len(agent_cols)
    if x.ndim != 3 or x.shape[-1] != expected_feat:
        raise ValueError(
            f"Dataset feature dimension mismatch: expected {expected_feat}, "
            f"got {x.shape[-1] if x.ndim == 3 else 'invalid'}."
        )

    feature_names = [str(col) for col in dataset.get("feature_cols", [])]
    if feature_names != agent_cols:
        raise ValueError(
            "Dataset feature_cols order does not match agent_cols. "
            f"expected={agent_cols[:3]}..., got={feature_names[:3]}..."
        )

    return dataset


def run_agent20_pipeline(
    config_path: str,
    *,
    factors_csv: str | Path,
    mother_panel_path: str | Path,
    raw_agent_panel_path: str | Path | None = None,
    skip_qlib_compute: bool = False,
    skip_npz: bool = False,
    max_missing_ratio: float = DEFAULT_MAX_MISSING_RATIO,
) -> dict[str, Any]:
    """End-to-end Agent-20 panel build: Qlib compute -> join -> preprocess -> optional npz."""
    config = load_config(config_path)
    validate_data_config(config)

    factors_df, agent_cols, factor_meta = load_factor_definitions(factors_csv)
    expressions = [factor_meta["mapping"][col]["factor_expression"] for col in agent_cols]

    data_cfg = config["data"]
    outputs_cfg = config["outputs"]
    mapping_path = outputs_cfg["feature_mapping_path"]
    save_json(factor_meta["mapping"], mapping_path)

    if skip_qlib_compute:
        if raw_agent_panel_path is None:
            raise ValueError("skip_qlib_compute=true requires raw_agent_panel_path.")
        agent_df = load_parquet(str(raw_agent_panel_path))
        _validate_agent_frame(agent_df, agent_cols)
    else:
        agent_df = compute_agent_factors(
            provider_uri=str(data_cfg["provider_uri"]),
            market=str(data_cfg["market"]),
            start_time=str(data_cfg["start_time"]),
            end_time=str(data_cfg["end_time"]),
            freq=str(data_cfg.get("freq", "day")),
            region=str(data_cfg.get("region", "cn")),
            expressions=expressions,
            agent_cols=agent_cols,
        )
        raw_path = raw_agent_panel_path or _default_raw_path(outputs_cfg["feature_panel_path"])
        save_parquet(agent_df, str(raw_path))

    mother_df = load_parquet(str(mother_panel_path))
    joined_df, join_stats = join_agent_to_mother(
        mother_df,
        agent_df,
        agent_cols,
        max_missing_ratio=max_missing_ratio,
    )
    panel_df, panel_stats = finalize_agent20_panel(joined_df, agent_cols, config)
    save_parquet(panel_df, outputs_cfg["feature_panel_path"])

    summary: dict[str, Any] = {
        "config_path": config_path,
        "factors_csv": str(Path(factors_csv).resolve()),
        "mother_panel_path": str(Path(mother_panel_path).resolve()),
        "factor_meta": {
            "num_factors": factor_meta["num_factors"],
            "source_csv": factor_meta["source_csv"],
        },
        "join": join_stats,
        "panel": panel_stats,
        "outputs": {
            "feature_panel_path": outputs_cfg["feature_panel_path"],
            "feature_mapping_path": mapping_path,
            "dataset_path": outputs_cfg["dataset_path"],
        },
    }

    if not skip_npz:
        dataset = build_agent20_dataset(config, agent_cols)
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
        description="Build Agent-20 CSI300 portfolio_v1 feature panel and npz dataset.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Data config YAML path (the agent20 configs live in the internal overlay).",
    )
    parser.add_argument(
        "--factors-csv",
        type=str,
        default=None,
        help="CSV with factor_name and factor_expression columns.",
    )
    parser.add_argument(
        "--mother-panel",
        type=str,
        default=None,
        help="Existing portfolio_v1 mother panel parquet path.",
    )
    parser.add_argument(
        "--raw-agent-panel",
        type=str,
        default=None,
        help="Optional path to save/load raw Qlib-computed agent factors.",
    )
    parser.add_argument(
        "--skip-qlib-compute",
        action="store_true",
        help="Reuse an existing raw agent parquet instead of querying Qlib.",
    )
    parser.add_argument(
        "--skip-npz",
        action="store_true",
        help="Only build the feature panel parquet; skip lookback npz export.",
    )
    parser.add_argument(
        "--max-missing-ratio",
        type=float,
        default=DEFAULT_MAX_MISSING_RATIO,
        help="Maximum allowed missing ratio per agent column after join.",
    )
    return parser


@dataclass(frozen=True)
class _Sourced:
    """A leaf value of a config tree together with the YAML file that wrote it."""

    value: Any
    source: Path


def _sourced(node: Any, source: Path) -> Any:
    if isinstance(node, dict):
        return {key: _sourced(value, source) for key, value in node.items()}
    return _Sourced(node, source)


def _sourced_tree(config_path: Path, stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """The ``extends`` tree merged exactly as ``factor_kernel.config_tree`` merges it.

    Every leaf is wrapped in ``_Sourced`` while mappings stay mappings, so ``deep_merge``
    makes the same decisions it makes for the real config (a later value, ``null``
    included, replaces an earlier one; two mappings merge). What survives is the leaf
    the real merge keeps, carrying the file it came from (internal #472).
    """
    path = config_path.resolve()
    if path in stack:
        chain = " -> ".join(str(p) for p in (*stack, path))
        raise ValueError(f"Circular config extends detected: {chain}")
    raw = load_yaml_config(path)
    extends = raw.get("extends") or []
    if isinstance(extends, (str, Path)):
        extends = [extends]
    merged: dict[str, Any] = {}
    for ref in extends:
        ref_path = Path(ref)
        if not ref_path.is_absolute():
            ref_path = path.parent / ref_path
        merged = deep_merge(merged, _sourced_tree(ref_path, (*stack, path)))
    current = {key: value for key, value in raw.items() if key != "extends"}
    return deep_merge(merged, _sourced(current, path))


def _declaring_file(config_path: str | Path, keys: tuple[str, ...]) -> Path | None:
    """The YAML file whose value for ``keys`` is the one the merged config ends up with."""
    node: Any = _sourced_tree(Path(config_path))
    for key in keys:
        node = node.get(key) if isinstance(node, dict) else None
    if isinstance(node, _Sourced) and node.value is not None:
        return node.source
    return None


def _config_relative(
    value: str | Path | None, config_path: str | Path, keys: tuple[str, ...]
) -> str | None:
    """Resolve a relative config path against the YAML file that declares it.

    An inherited value is anchored on the parent that wrote it, not on the child the
    CLI was given, so a child config kept elsewhere still finds the parent's files.
    """
    if not value:
        return None
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return str(path)
    declaring = _declaring_file(config_path, keys) or Path(config_path).resolve()
    return str((declaring.parent / path).resolve())


def main() -> None:
    """CLI entrypoint for ``python scripts/build_agent20_panel.py``."""
    args = _build_arg_parser().parse_args()
    config = load_config(args.config)
    agent_cfg = config.get("agent20", {})

    # A path given on the command line stays relative to the working directory; one written
    # in a config resolves against the YAML file that declares it, so the CLI runs from
    # anywhere and a child config may live in another directory than its parent.
    factors_csv = args.factors_csv or _config_relative(
        agent_cfg.get("factors_csv"), args.config, ("agent20", "factors_csv")
    )
    mother_panel = args.mother_panel or agent_cfg.get("mother_panel_path")
    raw_panel = args.raw_agent_panel or agent_cfg.get("raw_panel_path")

    if not factors_csv:
        raise ValueError(
            "Missing factors CSV. Pass --factors-csv or set agent20.factors_csv in config."
        )
    if not mother_panel:
        raise ValueError(
            "Missing mother panel path. Pass --mother-panel or set agent20.mother_panel_path in config."
        )

    summary = run_agent20_pipeline(
        args.config,
        factors_csv=factors_csv,
        mother_panel_path=mother_panel,
        raw_agent_panel_path=raw_panel,
        skip_qlib_compute=args.skip_qlib_compute,
        skip_npz=args.skip_npz,
        max_missing_ratio=args.max_missing_ratio,
    )

    print("Agent-20 pipeline completed.")
    print(f"Feature panel: {summary['outputs']['feature_panel_path']}")
    if summary.get("dataset_skipped"):
        print("NPZ export skipped (--skip-npz).")
    else:
        print(f"Dataset npz:   {summary['dataset_path']}")
        print(f"X shape:       {summary['dataset_shapes']['X']}")
    print(f"Report:        {summary['report_path']}")


def _looks_like_qlib_expression(expression: str) -> bool:
    tokens = ("$", "TS_", "RANK", "DELAY", "ZSCORE", "SIGN", "MAX", "ABS", "POW", "WMA")
    return any(token in expression for token in tokens)


def _normalize_panel_keys(df: pd.DataFrame, agent_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    if "datetime" not in out.columns or "instrument" not in out.columns:
        raise ValueError("Panel must contain datetime and instrument columns.")
    out["datetime"] = pd.to_datetime(out["datetime"])
    out["instrument"] = out["instrument"].astype(str).str.strip()
    cols = ["datetime", "instrument", *agent_cols]
    extra = [col for col in out.columns if col not in cols]
    return out[cols + extra].sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _validate_mother_panel(df: pd.DataFrame) -> None:
    missing = [col for col in MOTHER_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Mother panel missing required columns: {missing}")


def _validate_agent_frame(df: pd.DataFrame, agent_cols: list[str]) -> None:
    missing = [col for col in agent_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Raw agent panel missing columns: {missing[:5]}")
    _assert_unique_keys(_normalize_panel_keys(df, agent_cols), "raw agent")


def _assert_unique_keys(df: pd.DataFrame, name: str) -> None:
    duplicated = df.duplicated(subset=["datetime", "instrument"], keep=False)
    if duplicated.any():
        count = int(duplicated.sum())
        sample = df.loc[duplicated, ["datetime", "instrument"]].head(5)
        raise ValueError(
            f"{name} panel contains {count} duplicate (datetime, instrument) rows. Sample:\n{sample}"
        )


def _assert_labels_unchanged(before: pd.DataFrame, after: pd.DataFrame) -> None:
    for col in LABEL_COLS:
        if col not in before.columns:
            continue
        left = pd.to_numeric(before[col], errors="coerce")
        right = pd.to_numeric(after[col], errors="coerce")
        if not left.equals(right):
            raise ValueError(
                f"Join modified label column {col!r}; labels must be copied unchanged from mother."
            )


def _assert_split_unchanged(before: pd.DataFrame, after: pd.DataFrame) -> None:
    if not before[SPLIT_COL].astype(str).equals(after[SPLIT_COL].astype(str)):
        raise ValueError("Join modified split column; split must be copied unchanged from mother.")


def _missing_ratio_stats(df: pd.DataFrame, agent_cols: list[str]) -> dict[str, Any]:
    ratios = {col: float(df[col].isna().mean()) for col in agent_cols}
    return {
        "per_column": ratios,
        "mean_missing_ratio": float(np.mean(list(ratios.values()))),
        "max_missing_ratio": float(max(ratios.values())),
    }


def _coverage_stats(
    mother: pd.DataFrame,
    agent: pd.DataFrame,
    agent_cols: list[str],
) -> dict[str, Any]:
    mother_keys = mother[["datetime", "instrument"]].drop_duplicates()
    agent_keys = agent[["datetime", "instrument", *agent_cols]].dropna(subset=agent_cols[:1])
    matched = mother_keys.merge(
        agent_keys[["datetime", "instrument"]],
        on=["datetime", "instrument"],
        how="inner",
    )
    mother_inst = set(mother["instrument"].unique())
    agent_inst = set(agent["instrument"].unique())
    return {
        "mother_key_rows": int(len(mother_keys)),
        "agent_key_rows": int(len(agent_keys)),
        "matched_key_rows": int(len(matched)),
        "mother_key_match_ratio": float(len(matched) / max(len(mother_keys), 1)),
        "mother_instruments": int(len(mother_inst)),
        "agent_instruments": int(len(agent_inst)),
        "instrument_intersection_ratio": float(
            len(mother_inst & agent_inst) / max(len(mother_inst), 1)
        ),
    }


def _default_raw_path(feature_panel_path: str) -> str:
    path = Path(feature_panel_path)
    return str(path.with_name(path.stem.replace("_portfolio_v1", "") + "_raw.parquet"))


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
    return str(report_dir / f"agent20_pipeline_report_{market}.json")


__all__ = [
    "build_agent20_dataset",
    "compute_agent_factors",
    "finalize_agent20_panel",
    "join_agent_to_mother",
    "load_factor_definitions",
    "run_agent20_pipeline",
]
