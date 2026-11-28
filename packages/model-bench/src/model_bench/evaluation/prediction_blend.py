"""Blend multiple prediction parquet artifacts into one ensemble signal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from factor_kernel.schemas import validate_prediction_frame

KEY_COLS = ["datetime", "instrument", "split", "horizon"]
GROUP_COLS = ["datetime", "split", "horizon"]
BLEND_MODES = ("rank", "zscore", "raw")
JOIN_MODES = ("strict", "inner")


def blend_prediction_frames(
    frames: list[pd.DataFrame],
    *,
    weights: list[float] | None = None,
    mode: str = "rank",
    join: str = "strict",
    model_name: str | None = None,
    run_id: str | None = None,
    keep_component_preds: bool = False,
) -> pd.DataFrame:
    """Return a schema-compatible prediction frame with blended ``pred`` values.

    The default ``mode='rank'`` converts each model's predictions to per-date
    cross-sectional rank scores before averaging. This is usually safer than
    raw averaging when component models have very different prediction scales.
    """
    if len(frames) < 1:
        raise ValueError("At least one prediction frame is required.")

    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in BLEND_MODES:
        raise ValueError(f"Unknown blend mode: {mode!r}. Choose from {BLEND_MODES}.")

    normalized_join = str(join).strip().lower()
    if normalized_join not in JOIN_MODES:
        raise ValueError(f"Unknown join mode: {join!r}. Choose from {JOIN_MODES}.")

    blend_weights = _normalize_weights(weights, len(frames))
    prepared = [_prepare_frame(frame, idx) for idx, frame in enumerate(frames)]
    merged = _merge_frames(prepared, join=normalized_join)

    pred_cols = [f"pred_{idx}" for idx in range(len(prepared))]
    signal_cols = []
    for pred_col in pred_cols:
        signal_col = f"signal_{pred_col}"
        merged[signal_col] = _normalize_signal(
            merged,
            pred_col=pred_col,
            mode=normalized_mode,
        )
        signal_cols.append(signal_col)

    signal_matrix = merged[signal_cols].to_numpy(dtype=np.float64)
    merged["pred"] = signal_matrix @ np.asarray(blend_weights, dtype=np.float64)

    out = merged[KEY_COLS + ["pred", "target"]].copy()
    out["model_name"] = model_name or f"ensemble_{normalized_mode}"
    out["run_id"] = run_id or f"blend_{normalized_mode}_{len(frames)}components"

    if keep_component_preds:
        for pred_col in pred_cols:
            out[f"component_{pred_col}"] = merged[pred_col].to_numpy(dtype=np.float64)

    out = out.sort_values(KEY_COLS, kind="mergesort").reset_index(drop=True)
    validate_prediction_frame(out)
    return out


def blend_prediction_paths(
    input_paths: list[str | Path],
    output_path: str | Path,
    *,
    weights: list[float] | None = None,
    mode: str = "rank",
    join: str = "strict",
    model_name: str | None = None,
    run_id: str | None = None,
    keep_component_preds: bool = False,
    manifest_path: str | Path | None = None,
) -> Path:
    """Blend prediction parquet paths, write a parquet artifact, and return it."""
    paths = [Path(path) for path in input_paths]
    if not paths:
        raise ValueError("At least one input prediction path is required.")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise ValueError(f"Input prediction parquet not found: {missing}")

    frames = [pd.read_parquet(path) for path in paths]
    out_df = blend_prediction_frames(
        frames,
        weights=weights,
        mode=mode,
        join=join,
        model_name=model_name,
        run_id=run_id,
        keep_component_preds=keep_component_preds,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    manifest = {
        "output_path": str(out_path),
        "input_paths": [str(path) for path in paths],
        "weights": _normalize_weights(weights, len(paths)),
        "mode": str(mode).strip().lower(),
        "join": str(join).strip().lower(),
        "model_name": model_name or f"ensemble_{str(mode).strip().lower()}",
        "run_id": run_id or f"blend_{str(mode).strip().lower()}_{len(paths)}components",
        "num_rows": int(len(out_df)),
    }
    resolved_manifest_path = Path(manifest_path) if manifest_path else out_path.with_suffix(".json")
    resolved_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


def _prepare_frame(frame: pd.DataFrame, idx: int) -> pd.DataFrame:
    validate_prediction_frame(frame)
    work = frame.copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    duplicated = work.duplicated(KEY_COLS)
    if duplicated.any():
        raise ValueError(
            f"Prediction frame {idx} contains duplicate keys; "
            f"first duplicates: {work.loc[duplicated, KEY_COLS].head().to_dict('records')}"
        )
    return work[KEY_COLS + ["pred", "target"]].rename(
        columns={"pred": f"pred_{idx}", "target": f"target_{idx}"}
    )


def _merge_frames(frames: list[pd.DataFrame], *, join: str) -> pd.DataFrame:
    merged = frames[0].copy()
    base_keys = _key_index(frames[0])
    for idx, frame in enumerate(frames[1:], start=1):
        if join == "strict":
            component_keys = _key_index(frame)
            if not base_keys.equals(component_keys):
                missing_from_component = base_keys.difference(component_keys)
                extra_in_component = component_keys.difference(base_keys)
                raise ValueError(
                    f"Strict merge key mismatch for frame {idx}: "
                    f"missing={len(missing_from_component)}, extra={len(extra_in_component)}"
                )
        how = "inner" if join == "inner" else "left"
        before = len(merged)
        merged = merged.merge(frame, on=KEY_COLS, how=how, validate="one_to_one")
        if join == "strict" and len(merged) != before:
            raise ValueError(
                f"Strict merge lost rows while adding frame {idx}: before={before}, after={len(merged)}"
            )

    target_cols = [f"target_{idx}" for idx in range(len(frames))]
    pred_cols = [f"pred_{idx}" for idx in range(len(frames))]
    missing_pred = merged[pred_cols].isna().any(axis=1)
    if missing_pred.any():
        raise ValueError(
            "Strict merge found missing component predictions; "
            f"missing_rows={int(missing_pred.sum())}. Use --join inner to keep the intersection."
        )

    target_matrix = merged[target_cols].to_numpy(dtype=np.float64)
    if not np.allclose(target_matrix, target_matrix[:, [0]], rtol=1.0e-10, atol=1.0e-12):
        raise ValueError(
            "Component prediction frames have mismatched target values on aligned keys."
        )

    merged["target"] = merged["target_0"].astype(np.float64)
    return merged


def _key_index(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(
        frame[KEY_COLS].sort_values(KEY_COLS, kind="mergesort").reset_index(drop=True)
    )


def _normalize_signal(df: pd.DataFrame, *, pred_col: str, mode: str) -> pd.Series:
    values = df[pred_col].astype(np.float64)
    if mode == "raw":
        return values
    if mode == "zscore":
        return values.groupby([df[col] for col in GROUP_COLS], sort=False).transform(_zscore)
    if mode == "rank":
        return values.groupby([df[col] for col in GROUP_COLS], sort=False).transform(_rank_score)
    raise ValueError(f"Unknown blend mode: {mode!r}")


def _rank_score(values: pd.Series) -> pd.Series:
    if len(values) <= 1:
        return pd.Series(np.full(len(values), 0.5, dtype=np.float64), index=values.index)
    ranks = values.rank(method="average", ascending=True)
    return (ranks - 1.0) / float(len(values) - 1)


def _zscore(values: pd.Series) -> pd.Series:
    arr = values.to_numpy(dtype=np.float64)
    std = float(np.std(arr))
    if std <= 1.0e-12:
        return pd.Series(np.zeros(len(values), dtype=np.float64), index=values.index)
    return pd.Series((arr - float(np.mean(arr))) / std, index=values.index)


def _normalize_weights(weights: list[float] | None, n_items: int) -> list[float]:
    if n_items <= 0:
        raise ValueError("n_items must be positive.")
    if weights is None:
        return [1.0 / float(n_items)] * n_items
    if len(weights) != n_items:
        raise ValueError(f"Expected {n_items} weights, got {len(weights)}.")
    arr = cast(Any, np.asarray(weights, dtype=np.float64))
    if not np.isfinite(arr).all():
        raise ValueError("Blend weights must be finite numbers.")
    if (arr < 0.0).any():
        raise ValueError("Blend weights must be non-negative.")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("At least one blend weight must be positive.")
    return (arr / total).tolist()


def _resolve_run_dir_prediction_path(run_dir: str | Path, split: str) -> Path:
    normalized = str(split).strip().lower()
    if normalized in {"val", "valid", "validation"}:
        filename = "val_predictions.parquet"
    elif normalized == "test":
        filename = "test_predictions.parquet"
    elif normalized == "train":
        filename = "train_predictions.parquet"
    else:
        filename = f"{normalized}_predictions.parquet"
    return Path(run_dir) / "predictions" / filename


def _parse_weights(raw_weights: list[str] | None) -> list[float] | None:
    if raw_weights is None:
        return None
    values: list[float] = []
    for item in raw_weights:
        values.extend(float(value) for value in str(item).split(",") if value.strip())
    return values


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m model_bench.evaluation.prediction_blend",
        description=(
            "Blend multiple prediction parquet artifacts into one schema-compatible "
            "ensemble prediction artifact."
        ),
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        default=[],
        help="Prediction parquet path. Pass multiple times to blend multiple components.",
    )
    parser.add_argument(
        "--run-dir",
        dest="run_dirs",
        action="append",
        default=[],
        help="Run directory; resolves to predictions/<split>_predictions.parquet.",
    )
    parser.add_argument("--split", default="test", help="Split to use with --run-dir.")
    parser.add_argument("--output", required=True, help="Output blended prediction parquet path.")
    parser.add_argument(
        "--weights",
        nargs="+",
        default=None,
        help="Component weights, e.g. --weights 0.8 0.2 or --weights 0.8,0.2.",
    )
    parser.add_argument("--mode", choices=BLEND_MODES, default="rank", help="Blend mode.")
    parser.add_argument("--join", choices=JOIN_MODES, default="strict", help="Key alignment mode.")
    parser.add_argument("--model-name", default=None, help="Override output model_name column.")
    parser.add_argument("--run-id", default=None, help="Override output run_id column.")
    parser.add_argument(
        "--keep-component-preds",
        action="store_true",
        help="Keep raw component prediction columns in the output parquet.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional JSON manifest path. Defaults to output path with .json suffix.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    input_paths = [Path(path) for path in args.inputs]
    input_paths.extend(
        _resolve_run_dir_prediction_path(run_dir, args.split) for run_dir in args.run_dirs
    )
    out = blend_prediction_paths(
        input_paths,
        args.output,
        weights=_parse_weights(args.weights),
        mode=args.mode,
        join=args.join,
        model_name=args.model_name,
        run_id=args.run_id,
        keep_component_preds=bool(args.keep_component_preds),
        manifest_path=args.manifest,
    )
    print(f"Wrote blended predictions to {out}")


if __name__ == "__main__":
    main()
