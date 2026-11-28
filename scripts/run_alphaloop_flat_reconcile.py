#!/usr/bin/env python3
"""Run an isolated AlphaLoop-compatible flat-panel LightGBM experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import qlib
from qlib.data import D

from model_bench.training.lightgbm_alphaloop import (
    ALPHALOOP_LIGHTGBM_DEFAULTS,
    AlphaLoopLightGBMRegressor,
)
from model_bench.training.tabular_pipeline import prepare_training_target


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train lightgbm_alphaloop on AlphaLoop-compatible flat samples."
    )
    parser.add_argument("--feature-panel", required=True)
    parser.add_argument("--provider-uri", required=True)
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--end-date", default="2025-12-26")
    parser.add_argument("--train-start", default="2016-01-01")
    parser.add_argument("--train-end", default="2020-12-31")
    parser.add_argument("--valid-start", default="2021-01-01")
    parser.add_argument("--valid-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default="2025-12-26")
    parser.add_argument(
        "--alphaloop-score",
        default=None,
        help="Optional AlphaLoop score.parquet for key and prediction reconciliation.",
    )
    return parser.parse_args()


def _assign_split(values: pd.Series, args: argparse.Namespace) -> pd.Series:
    dates = pd.to_datetime(values)
    split = pd.Series("unused", index=values.index, dtype="object")
    split.loc[
        (dates >= pd.Timestamp(args.train_start)) & (dates <= pd.Timestamp(args.train_end))
    ] = "train"
    split.loc[
        (dates >= pd.Timestamp(args.valid_start)) & (dates <= pd.Timestamp(args.valid_end))
    ] = "valid"
    split.loc[(dates >= pd.Timestamp(args.test_start)) & (dates <= pd.Timestamp(args.test_end))] = (
        "test"
    )
    return split


def _alphaloop_preprocess(
    frame: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = frame.sort_values(["datetime", "instrument"]).reset_index(drop=True).copy()
    out[feature_cols] = out[feature_cols].fillna(0.0)
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], 0.0)
    for column in feature_cols:
        out[column] = out.groupby("datetime", sort=False)[column].transform(
            lambda values: (values.rank(pct=True) - 0.5) if len(values) > 1 else 0.0
        )
    before = len(out)
    out = out.dropna(subset=[label_col]).reset_index(drop=True)
    for column in [label_col]:
        out[column] = out.groupby("datetime", sort=False)[column].transform(
            lambda values: (values.rank(pct=True) - 0.5) if len(values) > 1 else 0.0
        )
    stats = {
        "rows_before_label_drop": int(before),
        "rows_after_label_drop": int(len(out)),
        "feature_nan_after_fill": int(out[feature_cols].isna().sum().sum()),
        "feature_inf_after_fill": int(np.isinf(out[feature_cols].to_numpy(dtype=np.float64)).sum()),
    }
    return out, stats


def _load_flat_dataset(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    panel = pd.read_parquet(args.feature_panel)
    feature_cols = [str(column) for column in panel.columns if str(column).startswith("factor_")]
    if not feature_cols:
        raise ValueError("No factor_* columns were found in the feature panel.")

    qlib.init(provider_uri=args.provider_uri, region="cn")
    label_expression = "Ref($close, -2) / Ref($close, -1) - 1"
    label = D.features(
        D.instruments(args.market),
        [label_expression],
        start_time=args.start_date,
        end_time=args.end_date,
        freq="day",
    ).reset_index()
    label_column = str(label.columns[-1])
    label = label.rename(columns={label_column: "label_1d"})
    panel["datetime"] = pd.to_datetime(panel["datetime"])
    label["datetime"] = pd.to_datetime(label["datetime"])
    merged = panel[["datetime", "instrument", *feature_cols]].merge(
        label[["datetime", "instrument", "label_1d"]],
        on=["datetime", "instrument"],
        how="inner",
        validate="one_to_one",
    )
    merged["split"] = _assign_split(merged["datetime"], args)
    processed, preprocess_stats = _alphaloop_preprocess(
        merged,
        feature_cols=feature_cols,
        label_col="label_1d",
    )
    processed = processed[processed["split"] != "unused"].reset_index(drop=True)

    dataset = {
        "X": processed[feature_cols].to_numpy(dtype=np.float32)[:, None, :],
        "y": processed[["label_1d"]].to_numpy(dtype=np.float32),
        "instrument": processed["instrument"].astype(str).to_numpy(dtype=object),
        "datetime": processed["datetime"].to_numpy(dtype="datetime64[ns]"),
        "split": processed["split"].astype(str).to_numpy(dtype=object),
        "feature_cols": np.asarray(feature_cols, dtype=object),
        "label_cols": np.asarray(["label_1d"], dtype=object),
        "dataset_layout": np.asarray("single_asset", dtype=object),
    }
    summary = {
        "source_panel": str(args.feature_panel),
        "provider_uri": str(args.provider_uri),
        "market": str(args.market),
        "label_expression": label_expression,
        "feature_count": len(feature_cols),
        "source_rows": int(len(panel)),
        "merged_rows": int(len(merged)),
        "finite_label_rows": int(merged["label_1d"].notna().sum()),
        "split_counts": processed["split"].value_counts().to_dict(),
        "date_range": [
            str(processed["datetime"].min()),
            str(processed["datetime"].max()),
        ],
        "preprocess": preprocess_stats,
    }
    return dataset, summary


def _fit_and_predict(dataset: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    x = np.asarray(dataset["X"])
    y = np.asarray(dataset["y"])[:, 0].astype(np.float64)
    dates = np.asarray(dataset["datetime"]).astype("datetime64[ns]")
    instruments = np.asarray(dataset["instrument"]).astype(str)
    splits = np.asarray(dataset["split"]).astype(str)
    features = x[:, -1, :]
    train_indices = np.flatnonzero(splits == "train")
    valid_indices = np.flatnonzero(splits == "valid")
    if not len(train_indices) or not len(valid_indices):
        raise ValueError("The flat dataset must contain train and valid rows.")

    prepared = prepare_training_target(
        target=y[train_indices],
        datetimes=dates[train_indices],
        target_transform="centered_cross_section_rank",
        target_rank_scale=1.0,
        rank_bins=10,
        date_equal_weight=False,
        ranking=False,
    )
    valid_prepared = prepare_training_target(
        target=y[valid_indices],
        datetimes=dates[valid_indices],
        target_transform="centered_cross_section_rank",
        target_rank_scale=1.0,
        rank_bins=10,
        date_equal_weight=False,
        ranking=False,
    )
    model = AlphaLoopLightGBMRegressor(**dict(ALPHALOOP_LIGHTGBM_DEFAULTS))
    model.fit(
        features[train_indices][prepared.row_indices],
        prepared.values,
        eval_set=[
            (
                features[valid_indices][valid_prepared.row_indices],
                valid_prepared.values,
            )
        ],
    )

    outputs: dict[str, pd.DataFrame] = {}
    for split in ("valid", "test"):
        indices = np.flatnonzero(splits == split)
        if not len(indices):
            continue
        prediction = model.predict(features[indices])
        outputs[split] = pd.DataFrame(
            {
                "datetime": pd.to_datetime(dates[indices]),
                "instrument": instruments[indices],
                "prediction": prediction,
                "target": y[indices],
            }
        )
    metadata = {
        "model": "lightgbm_alphaloop",
        "params": dict(ALPHALOOP_LIGHTGBM_DEFAULTS),
        "train_rows": int(len(prepared.values)),
        "valid_rows": int(len(valid_prepared.values)),
        "best_iteration": int(model.best_iteration_ or 0),
    }
    return outputs, metadata


def _reconcile(
    prediction: pd.DataFrame,
    score_path: str,
) -> dict[str, Any]:
    score = pd.read_parquet(score_path)
    left = prediction.rename(columns={"prediction": "kernel_prediction"})
    right = score.rename(columns={"score": "alphaloop_prediction"})
    merged = left.merge(
        right,
        on=["datetime", "instrument"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    overlap = merged[merged["_merge"] == "both"].copy()
    if overlap.empty:
        return {"kernel_rows": len(left), "alphaloop_rows": len(right), "overlap": 0}
    diff = overlap["kernel_prediction"] - overlap["alphaloop_prediction"]
    return {
        "kernel_rows": int(len(left)),
        "alphaloop_rows": int(len(right)),
        "overlap": int(len(overlap)),
        "kernel_only": int((merged["_merge"] == "left_only").sum()),
        "alphaloop_only": int((merged["_merge"] == "right_only").sum()),
        "prediction_corr": float(
            overlap["kernel_prediction"].corr(overlap["alphaloop_prediction"])
        ),
        "mean_abs_diff": float(diff.abs().mean()),
        "max_abs_diff": float(diff.abs().max()),
    }


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset, dataset_summary = _load_flat_dataset(args)
    outputs, train_summary = _fit_and_predict(dataset)

    np.savez_compressed(output_dir / "alphaloop_flat_dataset.npz", **dataset)
    for split, frame in outputs.items():
        frame.to_parquet(output_dir / f"{split}_predictions.parquet", index=False)

    summary: dict[str, Any] = {
        "artifact_spec": "alphaloop_flat_reconcile/v1",
        "dataset": dataset_summary,
        "train": train_summary,
        "predictions": {
            split: {
                "rows": int(len(frame)),
                "date_range": [str(frame["datetime"].min()), str(frame["datetime"].max())],
                "instruments": int(frame["instrument"].nunique()),
            }
            for split, frame in outputs.items()
        },
    }
    if args.alphaloop_score and "test" in outputs:
        summary["reconciliation"] = _reconcile(outputs["test"], args.alphaloop_score)
    (output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
