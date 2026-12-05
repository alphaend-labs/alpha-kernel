#!/usr/bin/env python
"""Regenerate the operator semantic golden baseline (SPEC-0005).

The reconciliation records in ``docs/reference/operator_semantic_mappings.md`` pin each
mapping against a real external source ("2026-08-14 CSI300: 241,909 shared keys,
0 value diff"). Those runs need market data and an external reference, so they
cannot run in CI -- which means nothing stops the local implementation drifting
between reconciliations.

This baseline closes that gap from the other side. It answers a narrower
question: *does the implementation still compute what it computed on the day the
mapping was reconciled?* A synthetic panel is enough for that, and it can run
everywhere.

The two are complementary and neither replaces the other:

- reconciliation  -> "matches the external source"  (real data, manual, dated)
- golden baseline -> "has not changed since then"   (synthetic, CI, every commit)

Usage:
    uv run python scripts/build_semantic_golden.py            # rewrite the baseline
    uv run python scripts/build_semantic_golden.py --check    # fail if it drifted
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.factors import FactorRunSpec, evaluate_factor_expression

DEFAULT_OUTPUT = Path("packages/factor-kernel/tests/golden/operator_semantic_baseline.json")

DATES = [
    "2024-01-02",
    "2024-01-03",
    "2024-01-04",
    "2024-01-05",
    "2024-01-08",
    "2024-01-09",
    "2024-01-10",
]

# Each row is chosen for a semantic edge the mapping table names explicitly.
#   d3  AAA missing        -> observed-row rolling, not calendar rolling
#   d2  CCC == 0           -> zero denominator for TS_PCTCHANGE
#   d4  CCC == -1          -> LOG1P singularity: log(0)
#   d6  all equal          -> constant cross-section (CS_STD 0, ZSCORE missing)
#   d7  one observation    -> single-point cross-section (sample std missing)
CLOSE: dict[str, list[float]] = {
    "AAA": [1.0, 2.0, math.nan, 4.0, 8.0, 7.0, 9.0],
    "BBB": [5.0, 5.0, 5.0, 5.0, 5.0, 7.0, math.nan],
    "CCC": [-0.5, 0.0, 2.0, -1.0, 3.0, 7.0, math.nan],
}
# A second field so TS_CORR is not the degenerate corr(x, x) == 1.
OPEN: dict[str, list[float]] = {
    "AAA": [1.0, 3.0, 2.0, 3.5, 9.0, 6.0, 9.5],
    "BBB": [5.0, 4.0, 6.0, 5.0, 4.0, 7.5, math.nan],
    "CCC": [-0.4, 1.0, 1.0, -1.5, 2.0, 6.5, math.nan],
}

# Caller-supplied industry labels (an external field).  AAA/BBB share G1 so
# the group mean is real; CCC alone in G2 pins "a group of one gives 0"; BBB's
# missing label on d5 pins "unknown group gives a missing value".
INDUSTRY: dict[str, list[str | None]] = {
    "AAA": ["G1"] * 7,
    "BBB": ["G1", "G1", "G1", "G1", None, "G1", "G1"],
    "CCC": ["G2"] * 7,
}

# One entry per row of the "已确认并已实现" table in
# docs/reference/operator_semantic_mappings.md. Canonical and compatibility variants sit
# next to each other on purpose: the baseline's job is to keep them distinct.
EXPRESSIONS = [
    "TS_PCTCHANGE($close, 1)",
    "TS_PCTCHANGE_ZERO_FILL($close, 1)",
    "TS_MAD($close, 3)",
    "TS_MAD_MEDIAN($close, 3)",
    "TS_KURT($close, 4)",
    "TS_KURT_BIASED($close, 4)",
    "TS_SKEW($close, 3)",
    "TS_SKEW_BIASED($close, 3)",
    "SKEW($close)",
    "SKEW_BIASED($close)",
    "KURT($close)",
    "KURT_BIASED($close)",
    "MEDIAN($close)",
    "SCALE($close)",
    "CS_SCALE($close, 2.0)",
    "TS_PRODUCT($close, 3)",
    "PROD($close, 3)",
    "REGRESSION_BETA($close, $open, 3)",
    "REGRESI($close, $open, 3)",
    "REGRESSION_BETA_SEQUENCE($close, 3, 3)",
    "REGRESSION_RESIDUAL_SEQUENCE($close, 3, 3)",
    "TS_CORR_SEQUENCE($close, 3)",
    "TS_COVARIANCE_SEQUENCE($close, 3)",
    "TS_MEAN($close, 3)",
    "SMA($close, 3, 2)",
    "SMA($close, 3, 1)",
    "SMA_EWM_ADJUSTED($close, 3, 2)",
    "RSI($close, 3)",
    "RSI_EMA_SPAN($close, 3)",
    "EMA($close, 3)",
    "WMA($close, 3)",
    "DECAY_LINEAR($close, 3)",
    "WMA_EXP_DECAY_0P9($close, 3)",
    "WMA_EXP_DECAY($close, 3, 0.5)",
    "LOG1P($close)",
    "INV($close)",
    "FLOOR($close)",
    "FILTER($close, $close > 0)",
    "SUMIF($close, 3, $close > 0)",
    "SUMAC($close, 3)",
    "TS_ZSCORE($close, 3)",
    "TS_MEDIAN($close, 3)",
    "TS_QUANTILE($close, 3, 0.75)",
    "CS_QUANTILE($close, 0.75)",
    "TS_CORR($close, $open, 3)",
    "TS_ARGMAX($close, 3)",
    "TS_ARGMIN($close, 3)",
    "HIGHDAY($close, 3)",
    "LOWDAY($close, 3)",
    "TS_ARGMAX_FROM_START($close, 3)",
    "TS_ARGMIN_FROM_START($close, 3)",
    "TS_COVARIANCE($close, $open, 3)",
    "TS_SLOPE($close, 3)",
    "TS_RSQUARE($close, 3)",
    "TS_RESI($close, 3)",
    "POW($close, 2)",
    "DELAY($close, 1)",
    "DELTA($close, 1)",
    "ZSCORE($close)",
    "ZSCORE_SAMPLE($close)",
    "CS_STD($close)",
    "CS_STD_SAMPLE($close)",
    "INDUSTRY_NEUTRALIZE($close, $industry)",
]


def build_leaf_frame(field: str) -> pd.DataFrame:
    values = OPEN if field == "$open" else CLOSE
    rows = [
        {"datetime": pd.Timestamp(date), "instrument": instrument, "value": series[index]}
        for instrument, series in values.items()
        for index, date in enumerate(DATES)
    ]
    return pd.DataFrame(rows)


def build_external_fields() -> dict[str, pd.DataFrame]:
    rows = [
        {"datetime": pd.Timestamp(date), "instrument": instrument, "value": labels[index]}
        for instrument, labels in INDUSTRY.items()
        for index, date in enumerate(DATES)
    ]
    return {"industry": pd.DataFrame(rows)}


def leaf_evaluator(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
    """Stand in for Qlib: return the raw field so every operator runs locally."""
    return build_leaf_frame(expression.strip())


def run_spec() -> FactorRunSpec:
    # instrument_observation_continuity forces local materialization, so the
    # baseline measures this package's semantics rather than Qlib's.
    return FactorRunSpec(
        provider_uri="/tmp/qlib-golden",
        market="csi300",
        start_time=DATES[0],
        end_time=DATES[-1],
        history_policy="instrument_observation_continuity",
        history_start_time=DATES[0],
    )


def evaluate(expression: str) -> list[dict[str, Any]]:
    frame = evaluate_factor_expression(
        expression,
        run_spec(),
        qlib_evaluator=leaf_evaluator,
        external_fields=build_external_fields(),
    )
    frame = frame.sort_values(["instrument", "datetime"]).reset_index(drop=True)
    return [
        {
            "instrument": str(row.instrument),
            "datetime": row.datetime.strftime("%Y-%m-%d"),
            # None rather than NaN: JSON has no NaN, and the distinction between
            # "missing" and "0.0" is the whole point of several mappings.
            "value": None if not np.isfinite(row.value) else round(float(row.value), 12),
        }
        for row in frame.itertuples()
    ]


def _jsonable(series: dict[str, list[float]]) -> dict[str, list[float | None]]:
    """JSON has no NaN; missing observations are part of the fixture's point."""
    return {
        instrument: [None if math.isnan(value) else value for value in values]
        for instrument, values in series.items()
    }


def build_baseline() -> dict[str, Any]:
    return {
        "note": (
            "Generated by scripts/build_semantic_golden.py. Do not hand-edit. "
            "A diff here means operator semantics changed -- see SPEC-0005."
        ),
        "fixture": {
            "dates": DATES,
            "close": _jsonable(CLOSE),
            "open": _jsonable(OPEN),
            "industry": INDUSTRY,
        },
        "results": {expression: evaluate(expression) for expression in EXPRESSIONS},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if the checked-in baseline differs from a fresh run.",
    )
    args = parser.parse_args()

    baseline = build_baseline()
    rendered = json.dumps(baseline, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    if args.check:
        if not args.output.is_file():
            print(f"Baseline missing: {args.output}", file=sys.stderr)
            return 1
        if args.output.read_text(encoding="utf-8") != rendered:
            print(
                f"Baseline is stale: {args.output}\n"
                "Operator semantics changed. If that is intended, regenerate with "
                "`uv run python scripts/build_semantic_golden.py` and explain the "
                "diff in the PR (SPEC-0005 change rules).",
                file=sys.stderr,
            )
            return 1
        print(f"Baseline up to date: {args.output}")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"Wrote {args.output} ({len(EXPRESSIONS)} expressions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
