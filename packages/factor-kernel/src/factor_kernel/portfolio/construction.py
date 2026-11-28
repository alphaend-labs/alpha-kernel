"""Signal selection and target construction helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

import numpy as np
import pandas as pd

from .execution_schema import EPS

T = TypeVar("T")


def rank_candidates(prediction_slice: pd.DataFrame, score_col: str = "pred") -> pd.DataFrame:
    ordered = prediction_slice.sort_values(
        [score_col, "instrument"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    ordered["rank"] = np.arange(1, len(ordered) + 1, dtype=np.int64)
    return ordered


def select_topk_candidates(
    prediction_slice: pd.DataFrame, top_k: int, score_col: str = "pred"
) -> pd.DataFrame:
    return rank_candidates(prediction_slice, score_col=score_col).head(top_k).copy()


def select_rebalance_candidates(
    prediction_slice: pd.DataFrame,
    *,
    current_holdings_df: pd.DataFrame,
    method: str,
    top_k: int,
    buffer: int = 0,
    drop_n: int | None = None,
    score_col: str = "pred",
) -> pd.DataFrame:
    normalized_method = str(method).strip().lower()
    if normalized_method not in {"topk", "topk_drop", "stable", "qlib_topk_drop"}:
        raise ValueError(
            "construction.method must be one of: topk, topk_drop, stable, qlib_topk_drop."
        )
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    ordered = rank_candidates(prediction_slice, score_col=score_col)
    if ordered.empty:
        return ordered

    desired_size = min(int(top_k), len(ordered))
    if normalized_method in {"topk", "qlib_topk_drop"} or current_holdings_df.empty:
        return ordered.head(desired_size).copy()

    current_instruments = set(current_holdings_df["instrument"].astype(str).tolist())
    if not current_instruments:
        return ordered.head(desired_size).copy()

    effective_buffer = int(buffer) if normalized_method == "stable" else 0
    effective_drop_n = int(top_k) if drop_n is None else int(drop_n)
    return _select_stable_candidates(
        ordered,
        current_instruments=current_instruments,
        desired_size=desired_size,
        buffer=effective_buffer,
        max_swaps=effective_drop_n,
    )


def build_qlib_topk_dropout_orders(
    *,
    prediction_slice: pd.DataFrame,
    current_holdings_df: pd.DataFrame,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    top_k: int,
    drop_n: int,
    nav: float,
    score_col: str = "pred",
    boundary_tie_cuts: list[str] | None = None,
    tie_score_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build qlib TopkDropout-style orders without rebalancing surviving holdings.

    qlib's TopkDropoutStrategy sells selected stale holdings, then allocates
    available cash across the new buys. Holdings that are not dropped drift
    naturally; they are not reset to equal weight every rebalance.

    When ``boundary_tie_cuts`` is given, the names of the cut points whose two
    sides carry equal scores are appended to it (see
    :func:`qlib_topk_drop_boundary_tie_cuts`). ``tie_score_col`` names the
    source score to compare (default ``score_col``): a ``selection_score``
    already made distinct by ``tie_break`` would hide the ties Qlib sees.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if drop_n <= 0:
        raise ValueError("drop_n must be positive.")
    if drop_n > top_k:
        raise ValueError("drop_n must be less than or equal to top_k.")

    ordered = rank_candidates(prediction_slice, score_col=score_col)
    empty_orders = _empty_qlib_order_frame()
    if ordered.empty:
        return (
            pd.DataFrame(
                columns=[
                    "signal_date",
                    "execution_date",
                    "instrument",
                    "pred",
                    "rank",
                    "target_weight",
                ]
            ),
            empty_orders,
        )

    current = current_holdings_df.copy()
    if current.empty:
        current = pd.DataFrame(columns=pd.Index(["instrument", "current_notional", "prev_weight"]))
    current["instrument"] = current["instrument"].astype(str)
    current["current_notional"] = pd.to_numeric(
        current.get("current_notional", 0.0), errors="coerce"
    ).fillna(0.0)
    current = current[current["current_notional"] > EPS].copy()

    ordered_instruments = ordered["instrument"].astype(str).tolist()
    current_instruments = current["instrument"].astype(str).tolist()
    current_set = set(current_instruments)

    score_by_instrument = ordered.set_index("instrument")[score_col].to_dict()
    tie_score_by_instrument = ordered.set_index("instrument")[tie_score_col or score_col].to_dict()
    if not current_instruments:
        buy = ordered_instruments[: min(int(top_k), len(ordered_instruments))]
        sell: list[str] = []
        if boundary_tie_cuts is not None:
            boundary_tie_cuts.extend(
                qlib_topk_drop_boundary_tie_cuts(
                    pool=ordered_instruments,
                    combined=[],
                    buy_count=int(top_k),
                    drop_n=int(drop_n),
                    score=lambda instrument: tie_score_by_instrument.get(instrument),
                )
            )
    else:
        last = sorted(
            [instrument for instrument in current_instruments if instrument in score_by_instrument],
            key=lambda instrument: _score_desc_instrument_asc_key(
                score_by_instrument.get(instrument), instrument
            ),
        )
        missing_current = sorted(
            [
                instrument
                for instrument in current_instruments
                if instrument not in score_by_instrument
            ]
        )
        last.extend(missing_current)

        today_count = max(int(drop_n) + int(top_k) - len(last), 0)
        pool = [instrument for instrument in ordered_instruments if instrument not in current_set]
        today = pool[:today_count]
        combined = sorted(
            list(dict.fromkeys([*last, *today])),
            key=lambda instrument: _score_desc_instrument_asc_key(
                score_by_instrument.get(instrument), instrument
            ),
        )
        bottom = set(combined[-int(drop_n) :])
        sell = [instrument for instrument in last if instrument in bottom]
        buy_count = max(len(sell) + int(top_k) - len(last), 0)
        buy = today[:buy_count]
        if boundary_tie_cuts is not None:
            boundary_tie_cuts.extend(
                qlib_topk_drop_boundary_tie_cuts(
                    pool=pool,
                    combined=combined,
                    buy_count=buy_count,
                    drop_n=int(drop_n),
                    score=lambda instrument: tie_score_by_instrument.get(instrument),
                )
            )

    decision_sell = list(sell)
    decision_buy = list(buy)

    current_notional = current.set_index("instrument")["current_notional"].to_dict()
    current_weight = current.set_index("instrument").get(
        "prev_weight", current["current_notional"] / max(float(nav), EPS)
    )
    if isinstance(current_weight, pd.Series):
        current_weight_map = current_weight.to_dict()
    else:
        current_weight_map = {}

    # Construction declares decisions only. The execution coordinator resolves
    # market eligibility, actual sell proceeds, per-order costs, and the final
    # buy budget after preflight. Qlib buy intents remain unresolved here and
    # are sized only after actual sell fills establish available cash.
    buy_notional = 0.0
    order_sell = decision_sell
    order_buy = decision_buy

    rows: list[dict[str, object]] = []
    execution_sequence = 0
    for instrument in order_sell:
        prev_notional = float(current_notional.get(instrument, 0.0))
        row = _qlib_order_row(
            signal_date=signal_date,
            execution_date=execution_date,
            instrument=instrument,
            prev_weight=float(current_weight_map.get(instrument, 0.0)),
            target_weight=0.0,
            prev_notional=prev_notional,
            target_notional=0.0,
            nav=nav,
            side="sell",
            execution_sequence=execution_sequence,
        )
        rows.append(row)
        execution_sequence += 1
    for instrument in order_buy:
        row = _qlib_order_row(
            signal_date=signal_date,
            execution_date=execution_date,
            instrument=instrument,
            prev_weight=0.0,
            target_weight=buy_notional / max(float(nav), EPS),
            prev_notional=0.0,
            target_notional=buy_notional,
            nav=nav,
            side="buy",
            execution_sequence=execution_sequence,
        )
        rows.append(row)
        execution_sequence += 1

    orders = pd.DataFrame(rows, columns=empty_orders.columns)
    targets = _qlib_target_frame(
        ordered=ordered,
        current=current,
        sell=order_sell,
        buy=order_buy,
        buy_notional=buy_notional,
        signal_date=signal_date,
        execution_date=execution_date,
        nav=nav,
    )
    return targets, orders.sort_values("execution_sequence").reset_index(drop=True)


def qlib_topk_drop_boundary_tie_cuts(
    *,
    pool: Sequence[T],
    combined: Sequence[T],
    buy_count: int,
    drop_n: int,
    score: Callable[[T], object],
) -> list[str]:
    """Name the TopkDropout cut points whose two sides carry equal scores.

    Qlib's ``TopkDropoutStrategy`` sorts with ``sort_values(ascending=False)``,
    which leaves the order of equal scores unspecified, while ``portfolio_v1``
    breaks ties by instrument code. The two backends can therefore only pick
    differently where a cut separates two equal scores:

    - ``sell``: the held-plus-candidates ``combined`` list cut ``drop_n`` from the end;
    - ``buy``: the non-held ``pool`` (score order) cut at ``buy_count``.

    The buy set is ``today[:buy_count]`` with ``today = pool[:today_count]`` and
    ``buy_count <= today_count``, so it is exactly ``pool[:buy_count]``. A tie at
    ``today_count`` itself only swaps two equal-score names that are both left
    unbought; they occupy the same place in ``combined``, so the sell side cannot
    change either. That cut is therefore not checked: on an empty book it sits at
    ``top_k + drop_n`` and would flag a day whose names ranked ``top_k + drop_n`` and
    ``top_k + drop_n + 1`` tie, which never changes the buys (internal #380 review).

    A tie that falls entirely inside the selected side does not change the
    decision and is not reported. Missing or non-finite scores compare as
    ``-inf``.
    """
    cuts: list[str] = []
    for name, ordered, cut in (
        ("sell", combined, len(combined) - int(drop_n)),
        ("buy", pool, int(buy_count)),
    ):
        if 0 < cut < len(ordered) and _nan_safe_score(score(ordered[cut - 1])) == _nan_safe_score(
            score(ordered[cut])
        ):
            cuts.append(name)
    return cuts


def summarize_boundary_ties(tie_dates: Sequence[pd.Timestamp]) -> dict[str, object]:
    """Result-level summary: from ``first_boundary_tie_date`` on, holdings may diverge from Qlib."""
    return {
        "boundary_tie_days": len(tie_dates),
        "first_boundary_tie_date": min(tie_dates) if tie_dates else None,
    }


def _select_stable_candidates(
    ordered: pd.DataFrame,
    *,
    current_instruments: set[str],
    desired_size: int,
    buffer: int,
    max_swaps: int,
) -> pd.DataFrame:
    if not current_instruments:
        return ordered.head(desired_size).copy()

    rank_series = ordered.set_index("instrument")["rank"]
    ranks = rank_series.to_dict()
    current = [instrument for instrument in current_instruments if instrument in ranks]
    if not current:
        return ordered.head(desired_size).copy()

    buffer_rank = int(desired_size) + max(int(buffer), 0)
    resolved_max_swaps = max(int(max_swaps), 0)

    selected = set(current)
    protected = {
        instrument for instrument in current if int(ranks.get(instrument, 10**9)) <= buffer_rank
    }
    replaceable = sorted(
        [instrument for instrument in current if instrument not in protected],
        key=lambda instrument: (int(ranks.get(instrument, 10**9)), instrument),
        reverse=True,
    )
    newcomers = [
        instrument
        for instrument in ordered["instrument"].astype(str).tolist()
        if instrument not in selected
    ]

    swaps = 0
    for candidate in newcomers:
        if len(selected) < desired_size:
            selected.add(candidate)
            continue
        if swaps >= resolved_max_swaps or not replaceable:
            break
        worst = replaceable[0]
        if int(ranks.get(candidate, 10**9)) >= int(ranks.get(worst, 10**9)):
            continue
        selected.remove(worst)
        selected.add(candidate)
        replaceable.pop(0)
        swaps += 1

    if len(selected) < desired_size:
        for candidate in ordered["instrument"].astype(str).tolist():
            if candidate in selected:
                continue
            selected.add(candidate)
            if len(selected) >= desired_size:
                break

    out = ordered[ordered["instrument"].astype(str).isin(selected)].copy()
    out = (
        out.sort_values(["rank", "instrument"], ascending=[True, True], kind="mergesort")
        .head(desired_size)
        .reset_index(drop=True)
    )
    out["rank"] = np.arange(1, len(out) + 1, dtype=np.int64)
    return out


def _empty_qlib_order_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "signal_date",
            "execution_date",
            "instrument",
            "prev_weight",
            "target_weight",
            "delta_weight",
            "prev_notional",
            "target_notional",
            "delta_notional",
            "side",
            "buy_priority",
            "execution_sequence",
        ]
    )


def _qlib_order_row(
    *,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    instrument: str,
    prev_weight: float,
    target_weight: float,
    prev_notional: float,
    target_notional: float,
    nav: float,
    side: str,
    execution_sequence: int,
) -> dict[str, object]:
    delta_notional = float(target_notional) - float(prev_notional)
    return {
        "signal_date": signal_date,
        "execution_date": execution_date,
        "instrument": instrument,
        "prev_weight": float(prev_weight),
        "target_weight": float(target_weight),
        "delta_weight": delta_notional / max(float(nav), 1.0e-12),
        "prev_notional": float(prev_notional),
        "target_notional": float(target_notional),
        "delta_notional": delta_notional,
        "side": side,
        "buy_priority": int(execution_sequence) if side == "buy" else -1,
        "execution_sequence": int(execution_sequence),
    }


def _qlib_target_frame(
    *,
    ordered: pd.DataFrame,
    current: pd.DataFrame,
    sell: list[str],
    buy: list[str],
    buy_notional: float,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    nav: float,
) -> pd.DataFrame:
    score_cols = ordered.set_index("instrument")[["pred", "rank"]].to_dict("index")
    sell_set = set(sell)
    current_kept = [
        instrument
        for instrument in current["instrument"].astype(str).tolist()
        if instrument not in sell_set
    ]
    rows: list[dict[str, object]] = []
    current_notional = current.set_index("instrument")["current_notional"].to_dict()
    for instrument in [*current_kept, *buy]:
        score = score_cols.get(instrument, {})
        notional = (
            float(buy_notional)
            if instrument in set(buy)
            else float(current_notional.get(instrument, 0.0))
        )
        rows.append(
            {
                "signal_date": signal_date,
                "execution_date": execution_date,
                "instrument": instrument,
                "pred": float(score.get("pred", np.nan)),
                "rank": int(score.get("rank", 10**9)),
                "target_weight": notional / max(float(nav), EPS),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["signal_date", "execution_date", "instrument", "pred", "rank", "target_weight"]
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["rank", "instrument"], ascending=[True, True], kind="mergesort")
        .reset_index(drop=True)
    )


def _nan_safe_score(value: object) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return float("-inf")
    return score if np.isfinite(score) else float("-inf")


def _score_desc_instrument_asc_key(value: object, instrument: str) -> tuple[float, str]:
    """Match the shared score-desc/instrument-asc selection order.

    Negating only the numeric primary key avoids ``reverse=True`` accidentally
    reversing the deterministic instrument tie-break for missing scores.
    """
    return (-_nan_safe_score(value), str(instrument))


def score_signal_stability(
    prediction_slice: pd.DataFrame,
    previous_prediction_slice: pd.DataFrame | None,
    *,
    penalty_strength: float,
) -> tuple[pd.DataFrame, float, float]:
    """Add stable ranking scores and return adjacent-signal diagnostics."""
    scored = prediction_slice.copy()
    scored["signal_score"] = _rank_score(scored)
    scored["signal_change"] = 0.0
    scored["adjusted_signal_score"] = scored["signal_score"]
    if previous_prediction_slice is None or previous_prediction_slice.empty:
        return scored, 0.0, 0.0

    previous = previous_prediction_slice[["instrument"]].copy()
    previous["prev_signal_score"] = _rank_score(previous_prediction_slice)
    scored = scored.merge(previous, on="instrument", how="left")
    overlap = scored["prev_signal_score"].notna()
    if overlap.any():
        scored.loc[overlap, "signal_change"] = (
            scored.loc[overlap, "signal_score"] - scored.loc[overlap, "prev_signal_score"]
        ).abs()
    scored.loc[~overlap, "signal_change"] = scored.loc[~overlap, "signal_score"]

    rank_score_overlap_corr = 0.0
    if int(overlap.sum()) >= 2:
        corr = scored.loc[overlap, "signal_score"].corr(
            scored.loc[overlap, "prev_signal_score"], method="pearson"
        )
        rank_score_overlap_corr = 0.0 if pd.isna(corr) else float(corr)
    union_scores = scored[["instrument", "signal_score", "prev_signal_score"]].copy()
    union_scores["signal_score"] = union_scores["signal_score"].fillna(0.0)
    previous_only = previous.loc[
        ~previous["instrument"].astype(str).isin(scored["instrument"].astype(str)),
        ["instrument", "prev_signal_score"],
    ].copy()
    if not previous_only.empty:
        previous_only["signal_score"] = 0.0
        union_scores = pd.concat([union_scores, previous_only], axis=0, ignore_index=True)
    union_scores["prev_signal_score"] = union_scores["prev_signal_score"].fillna(0.0)
    rank_score_churn = float(
        (union_scores["signal_score"] - union_scores["prev_signal_score"]).abs().mean()
    )

    previous_score = scored["prev_signal_score"].fillna(0.0)
    upward_jump = (scored["signal_score"] - previous_score).clip(lower=0.0)
    scored["adjusted_signal_score"] = scored["signal_score"] - float(penalty_strength) * upward_jump
    return scored, rank_score_overlap_corr, rank_score_churn


def _rank_score(prediction_slice: pd.DataFrame) -> pd.Series:
    ordered = rank_candidates(prediction_slice)
    n = len(ordered)
    if n <= 1:
        scores = pd.Series(1.0, index=ordered.index, dtype=np.float64)
    else:
        scores = 1.0 - (ordered["rank"].astype(float) - 1.0) / float(n - 1)
    score_by_instrument = dict(zip(ordered["instrument"].astype(str), scores, strict=False))
    return prediction_slice["instrument"].astype(str).map(score_by_instrument).astype(float)


def select_stable_topk_candidates(
    prediction_slice: pd.DataFrame,
    *,
    current_instruments: set[str],
    top_k: int,
    buffer: int = 0,
    topk_drop: int | None = None,
) -> pd.DataFrame:
    """Select candidates with turnover controls for stable rebalancing.

    Rules:
    - Existing positions within top_k + buffer are protected from forced exit.
    - New entries are prioritized from the best-ranked non-held names.
    - At most topk_drop swaps are allowed per rebalance.
    """
    ordered = select_topk_candidates(prediction_slice, top_k=len(prediction_slice))
    if ordered.empty:
        return ordered
    if not current_instruments:
        return ordered.head(top_k).copy()

    rank_series = ordered.set_index("instrument")["rank"]
    ranks = rank_series.to_dict()
    current = [ins for ins in current_instruments if ins in ranks]
    if not current:
        return ordered.head(top_k).copy()

    desired_size = min(int(top_k), len(ordered))
    buffer_rank = int(top_k) + max(int(buffer), 0)
    max_swaps = int(topk_drop) if topk_drop is not None else int(top_k)
    max_swaps = max(max_swaps, 0)

    selected = set(current)
    protected = {ins for ins in current if int(ranks.get(ins, 10**9)) <= buffer_rank}
    replaceable = sorted(
        [ins for ins in current if ins not in protected],
        key=lambda ins: (int(ranks.get(ins, 10**9)), ins),
        reverse=True,
    )
    newcomers = [ins for ins in ordered["instrument"].tolist() if ins not in selected]

    swaps = 0
    for candidate in newcomers:
        if len(selected) < desired_size:
            selected.add(candidate)
            continue
        if swaps >= max_swaps or not replaceable:
            break
        worst = replaceable[0]
        if int(ranks.get(candidate, 10**9)) >= int(ranks.get(worst, 10**9)):
            continue
        selected.remove(worst)
        selected.add(candidate)
        replaceable.pop(0)
        swaps += 1

    if len(selected) < desired_size:
        for candidate in ordered["instrument"].tolist():
            if candidate in selected:
                continue
            selected.add(candidate)
            if len(selected) >= desired_size:
                break

    out = ordered[ordered["instrument"].isin(selected)].copy()
    out = out.sort_values(["rank", "instrument"], ascending=[True, True], kind="mergesort").head(
        desired_size
    )
    out["rank"] = np.arange(1, len(out) + 1, dtype=np.int64)
    return out.reset_index(drop=True)


def build_equal_weight_targets(
    candidates_df: pd.DataFrame,
    *,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    total_weight: float,
) -> pd.DataFrame:
    out = candidates_df[["instrument", "pred", "rank"]].copy()
    if out.empty:
        out["target_weight"] = pd.Series(dtype=np.float64)
    else:
        out["target_weight"] = float(total_weight) / float(len(out))
    out["signal_date"] = signal_date
    out["execution_date"] = execution_date
    return out[["signal_date", "execution_date", "instrument", "pred", "rank", "target_weight"]]


def current_holdings_frame(holdings_notional: pd.Series, nav: float) -> pd.DataFrame:
    if holdings_notional.empty:
        return pd.DataFrame(columns=pd.Index(["instrument", "current_notional", "prev_weight"]))
    out = (
        holdings_notional.rename("current_notional")
        .reset_index()
        .rename(columns={"index": "instrument"})
    )
    out["current_notional"] = pd.to_numeric(out["current_notional"], errors="coerce").fillna(0.0)
    out = out[out["current_notional"] > EPS].copy()
    out = out.groupby("instrument", as_index=False, sort=False)["current_notional"].sum()
    out["prev_weight"] = out["current_notional"] / max(float(nav), EPS)
    return out


def build_rebalance_orders(
    *,
    current_holdings_df: pd.DataFrame,
    target_weights_df: pd.DataFrame,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    nav: float,
    min_trade_threshold: float = 0.0,
) -> pd.DataFrame:
    current = current_holdings_df.rename(columns={"instrument": "instrument"}).copy()
    if not current.empty:
        current["current_notional"] = pd.to_numeric(
            current.get("current_notional", 0.0), errors="coerce"
        ).fillna(0.0)
        current = current[current["current_notional"] > EPS].copy()
        current = (
            current.groupby("instrument", as_index=False, sort=False)
            .agg(current_notional=("current_notional", "sum"))
            .assign(prev_weight=lambda frame: frame["current_notional"] / max(float(nav), EPS))
        )
    target_columns = ["instrument", "target_weight"]
    if "rank" in target_weights_df.columns:
        target_columns.append("rank")
    target = target_weights_df[target_columns].copy()
    target["buy_priority"] = (
        pd.to_numeric(target["rank"], errors="coerce")
        if "rank" in target.columns
        else np.arange(len(target), dtype=np.int64)
    )
    if not target.empty:
        target = target.groupby("instrument", as_index=False, sort=False).agg(
            target_weight=("target_weight", "sum"),
            buy_priority=("buy_priority", "min"),
        )
    merged = current.merge(target, on="instrument", how="outer")
    merged["signal_date"] = signal_date
    merged["execution_date"] = execution_date
    if "prev_weight" not in merged.columns:
        merged["prev_weight"] = 0.0
    else:
        merged["prev_weight"] = pd.to_numeric(merged["prev_weight"], errors="coerce").fillna(0.0)
    if "current_notional" not in merged.columns:
        merged["current_notional"] = 0.0
    else:
        merged["current_notional"] = pd.to_numeric(
            merged["current_notional"], errors="coerce"
        ).fillna(0.0)
    merged["target_weight"] = pd.to_numeric(merged["target_weight"], errors="coerce").fillna(0.0)
    merged["target_notional"] = merged["target_weight"] * float(nav)
    merged["prev_notional"] = merged["current_notional"]
    merged["delta_notional"] = merged["target_notional"] - merged["prev_notional"]
    merged["delta_weight"] = merged["delta_notional"] / max(float(nav), EPS)
    threshold = max(float(min_trade_threshold), 0.0)
    if threshold > 0.0:
        small_move = merged["delta_weight"].abs() < threshold
        merged.loc[small_move, "target_weight"] = merged.loc[small_move, "prev_weight"]
        merged.loc[small_move, "target_notional"] = merged.loc[small_move, "prev_notional"]
        merged.loc[small_move, "delta_notional"] = 0.0
        merged.loc[small_move, "delta_weight"] = 0.0
    merged["side"] = np.where(
        merged["delta_notional"] > EPS,
        "buy",
        np.where(merged["delta_notional"] < -EPS, "sell", "hold"),
    )
    dust_empty = (
        merged["side"].eq("hold")
        & (merged["prev_notional"] <= EPS)
        & (merged["target_notional"] <= EPS)
    )
    merged = merged[~dust_empty].copy()
    merged["buy_priority"] = pd.to_numeric(merged["buy_priority"], errors="coerce").fillna(
        np.iinfo(np.int64).max
    )
    merged["_execution_phase"] = merged["side"].map({"sell": 0, "buy": 1, "hold": 2})
    merged = merged.sort_values(
        ["_execution_phase", "buy_priority", "instrument"], kind="mergesort"
    ).reset_index(drop=True)
    merged["execution_sequence"] = np.arange(len(merged), dtype=np.int64)
    merged.loc[~merged["side"].eq("buy"), "buy_priority"] = -1
    merged["buy_priority"] = merged["buy_priority"].astype(np.int64)
    return merged[
        [
            "signal_date",
            "execution_date",
            "instrument",
            "prev_weight",
            "target_weight",
            "delta_weight",
            "prev_notional",
            "target_notional",
            "delta_notional",
            "side",
            "buy_priority",
            "execution_sequence",
        ]
    ].reset_index(drop=True)
