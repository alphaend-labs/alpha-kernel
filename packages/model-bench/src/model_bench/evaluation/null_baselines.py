"""Null-model baselines for separating real alpha from strategy-side effects.

Given an existing prediction parquet (produced by the training stage), this
module replaces the ``pred`` column with a synthetic signal that carries no
model information, while preserving the (datetime, instrument, split,
horizon, target, ...) columns. The result is a drop-in prediction artifact
that can be fed into the existing evaluation pipeline via
``eval.prediction_paths`` and compared against real models on identical
strategies (TopK Daily, TopK 5D, Drop5, Stable Buf3, ...).

Motivation: low-frequency / buffered strategies (5D, Drop5, Stable) tend to
produce Sharpe >= 0.9 even on weak signals because they amortise turnover
cost. To estimate how much of that Sharpe is genuine alpha vs the
frequency-reduction artifact itself, run the same backtest stack on null
predictions. Any Sharpe above the null is attributable to the model.

Supported baseline kinds:
    random              IID uniform noise, reseeded per row. RankIC ~ 0.
    constant            Same prediction for every row. Equal-weight universe.
    persistent          Previous trading-day realized 1d return as today's
                        prediction, broadcast to every horizon (1d momentum
                        baseline). Requires a '1d' horizon row per
                        (instrument, datetime) in the template.
    reverse_persistent  Negative of the previous 1d realized return
                        (1d reversal baseline). Same horizon requirement.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from factor_kernel.schemas import validate_prediction_frame

NULL_KINDS = ("random", "constant", "persistent", "reverse_persistent")


def generate_null_predictions(
    template_df: pd.DataFrame,
    kind: str,
    seed: int = 0,
    model_name: str | None = None,
    run_id: str | None = None,
) -> pd.DataFrame:
    """Return a copy of ``template_df`` with ``pred`` replaced by a null signal.

    ``template_df`` must satisfy the prediction-frame schema (see
    ``evaluation/schemas.py``). All non-``pred`` columns are preserved so
    downstream RankIC / backtest code sees an identical universe and labels.
    """
    if kind not in NULL_KINDS:
        raise ValueError(f"Unknown null baseline kind: {kind!r}. Choose from {NULL_KINDS}.")
    validate_prediction_frame(template_df)

    out = template_df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"])

    if kind == "random":
        rng = np.random.default_rng(seed)
        out["pred"] = rng.uniform(-1.0, 1.0, size=len(out)).astype(np.float64)
    elif kind == "constant":
        out["pred"] = np.zeros(len(out), dtype=np.float64)
    elif kind in {"persistent", "reverse_persistent"}:
        # Broadcast yesterday's realized 1d return across all horizons.
        # Naive per-horizon target.shift(1) leaks (N-1)/N overlap for N-day
        # forward labels, inflating RankIC mechanically on 5d/10d.
        normalized_horizon = out["horizon"].astype(str).str.strip().str.lower()
        one_day_mask = normalized_horizon == "1d"
        if not one_day_mask.any():
            raise ValueError(
                "persistent/reverse_persistent baseline requires a '1d' horizon "
                "row per (instrument, datetime) to compute realized previous-day "
                "returns. Template has horizons: "
                f"{sorted(out['horizon'].astype(str).unique())}."
            )
        one_day = (
            out.loc[one_day_mask, ["split", "instrument", "datetime", "target"]]
            .sort_values(["split", "instrument", "datetime"])
            .reset_index(drop=True)
        )
        one_day["prev_realized_1d"] = one_day.groupby(["split", "instrument"], sort=False)[
            "target"
        ].shift(1)
        sign = -1.0 if kind == "reverse_persistent" else 1.0
        out = out.merge(
            one_day[["split", "instrument", "datetime", "prev_realized_1d"]],
            on=["split", "instrument", "datetime"],
            how="left",
        )
        out["pred"] = (sign * out["prev_realized_1d"]).astype(np.float64)
        out = out.drop(columns=["prev_realized_1d"])
        out = out.dropna(subset=["pred"]).reset_index(drop=True)

    if model_name is not None:
        out["model_name"] = model_name
    else:
        out["model_name"] = f"null_{kind}"
    if run_id is not None:
        out["run_id"] = run_id
    else:
        out["run_id"] = f"null_{kind}_seed{seed}"

    validate_prediction_frame(out)
    return out


def generate_null_predictions_from_path(
    input_path: str | Path,
    output_path: str | Path,
    kind: str,
    seed: int = 0,
    model_name: str | None = None,
    run_id: str | None = None,
) -> Path:
    """Read a prediction parquet, write a null-baseline parquet, return path."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    if not in_path.exists():
        raise ValueError(f"Input prediction parquet not found: {in_path}")
    template = pd.read_parquet(in_path)
    null_df = generate_null_predictions(
        template, kind=kind, seed=seed, model_name=model_name, run_id=run_id
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    null_df.to_parquet(out_path, index=False)
    return out_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m model_bench.evaluation.null_baselines",
        description=(
            "Generate a null-baseline prediction parquet from an existing one. "
            "The output can be evaluated through the standard eval pipeline by "
            "pointing eval.prediction_paths at it."
        ),
    )
    parser.add_argument("--input", required=True, help="Path to a real prediction parquet.")
    parser.add_argument(
        "--output", required=True, help="Path to write the null prediction parquet."
    )
    parser.add_argument("--kind", required=True, choices=NULL_KINDS, help="Null baseline kind.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the random baseline.")
    parser.add_argument("--model-name", default=None, help="Override model_name column.")
    parser.add_argument("--run-id", default=None, help="Override run_id column.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    out = generate_null_predictions_from_path(
        input_path=args.input,
        output_path=args.output,
        kind=args.kind,
        seed=args.seed,
        model_name=args.model_name,
        run_id=args.run_id,
    )
    print(f"Wrote null baseline ({args.kind}) to {out}")


if __name__ == "__main__":
    main()
