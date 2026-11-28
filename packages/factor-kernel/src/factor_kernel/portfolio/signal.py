"""Prepare deterministic selection signals for portfolio construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

SUPPORTED_TIE_BREAKS = {"instrument_asc", "none"}


def prepare_selection_signal(
    prediction_slice: pd.DataFrame,
    *,
    score_col: str,
    tie_break: str,
) -> pd.DataFrame:
    """Attach a shared selection score without changing the source prediction.

    Portfolio construction consumes ``selection_score``.  The original ``pred``
    and any adjusted source score remain available for diagnostics and audit.
    """
    if tie_break not in SUPPORTED_TIE_BREAKS:
        raise ValueError("tie_break must be one of: instrument_asc, none.")
    if prediction_slice.empty:
        out = prediction_slice.copy()
        out["selection_score"] = pd.Series(dtype=float)
        out["selection_tie_size"] = pd.Series(dtype="int64")
        out["selection_rank"] = pd.Series(dtype="int64")
        return out
    if "instrument" not in prediction_slice.columns or score_col not in prediction_slice.columns:
        raise ValueError(
            "prediction slice must contain instrument and the configured selection score column."
        )

    out = prediction_slice.copy()
    if not out.index.is_unique:
        # selection_score/selection_rank are assigned positionally via ``.loc[ordered.index]``,
        # which requires a unique index on the cross-section slice.
        raise ValueError("prepare_selection_signal requires a unique index per cross-section.")
    source_score = pd.to_numeric(out[score_col], errors="coerce")
    out["selection_score"] = source_score
    out["selection_tie_size"] = source_score.groupby(source_score, dropna=False).transform("size")

    ordered = out.assign(
        _selection_source_score=source_score,
        _selection_missing_score=source_score.isna(),
    ).sort_values(
        ["_selection_missing_score", "_selection_source_score", "instrument"],
        ascending=[True, False, True],
        kind="mergesort",
        na_position="last",
    )
    # selection_rank is a deterministic audit column emitted for every tie_break mode.
    out.loc[ordered.index, "selection_rank"] = np.arange(1, len(ordered) + 1, dtype=np.int64)
    if tie_break == "none":
        return out
    out.loc[ordered.index, "selection_score"] = np.arange(len(ordered), 0, -1, dtype=float)
    return out
