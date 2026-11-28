"""Eval-stage cross-sectional neutralization of prediction frames (SPEC-0007).

The eval stage can regress every split's ``pred`` on point-in-time exposures
(industry dummies, log market cap, ...) date by date and hand the residual to the
metrics and the backtest engines. The numerics live in
``factor_kernel.factors.neutralization``; this module only adapts the long
prediction frame (one row per ``datetime, instrument, horizon``) to the kernel's
single-factor panel, keeps the raw signal for the audit trail and drops rows the
kernel refused to neutralize -- a missing exposure never falls back to the raw
prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_kernel.factors import (
    EXPOSURE_DIGEST_SCHEME,
    NeutralizationSpec,
    evaluate_neutralization,
    exposure_panel_digest,
    neutralize_factor_panel,
)
from factor_kernel.schemas import validate_prediction_frame

from .config import validate_eval_neutralization_config

_KEYS = ["datetime", "instrument"]
_DEFAULT_ACTIVE_SHARE_TOP_K = 50
# Random-basket yardstick for the active share: draws per date and a fixed seed so
# the same inputs always report the same baseline.
_RANDOM_BASKET_DRAWS = 200
_RANDOM_BASKET_SEED = 86


@dataclass(frozen=True)
class ExposureIdentity:
    """Content identity of the exposure slice the stage neutralized against."""

    digest: str
    rows: int
    pinned: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "exposure_digest": self.digest,
            "exposure_digest_scheme": EXPOSURE_DIGEST_SCHEME,
            "exposure_digest_rows": self.rows,
            "exposure_digest_pinned": self.pinned is not None,
        }


@dataclass(frozen=True)
class SplitNeutralization:
    """Neutralized prediction frame for one split plus everything needed to audit it."""

    split: str
    frame: pd.DataFrame
    audit_frame: pd.DataFrame
    daily_diagnostics: pd.DataFrame
    coefficients: pd.DataFrame
    ic_daily: pd.DataFrame
    summary: dict[str, Any]


def load_exposure_panel(
    path: str | Path,
    *,
    columns: list[str],
    start: Any | None = None,
    end: Any | None = None,
) -> pd.DataFrame:
    """Read the ``datetime, instrument, <exposure columns>`` panel, optionally date-sliced."""
    in_path = Path(path)
    required = list(dict.fromkeys([*_KEYS, *columns]))
    if in_path.suffix.lower() == ".parquet":
        panel = pd.read_parquet(in_path, columns=required)
    elif in_path.suffix.lower() == ".csv":
        panel = pd.read_csv(in_path, usecols=required)
    else:
        raise ValueError("Neutralization exposure panel must be parquet or CSV.")
    panel["datetime"] = pd.to_datetime(panel["datetime"])
    if start is not None:
        panel = panel[panel["datetime"] >= pd.Timestamp(start)]
    if end is not None:
        panel = panel[panel["datetime"] <= pd.Timestamp(end)]
    return panel.reset_index(drop=True)


def neutralize_prediction_frame(
    prediction_df: pd.DataFrame,
    exposure_df: pd.DataFrame,
    *,
    spec: NeutralizationSpec,
    split: str = "test",
    active_share_top_k: int = _DEFAULT_ACTIVE_SHARE_TOP_K,
) -> SplitNeutralization:
    """Replace ``pred`` with its daily OLS residual, one regression per date and horizon."""
    validate_prediction_frame(prediction_df)
    work = prediction_df.copy()
    work["datetime"] = pd.to_datetime(work["datetime"])
    work["instrument"] = work["instrument"].astype(str).str.strip()
    exposure_columns = [item.column for item in spec.exposures]
    overlapping = sorted(set(exposure_columns) & set(work.columns))
    if overlapping:
        raise ValueError(f"Prediction frame must not carry exposure columns: {overlapping}")

    audit_parts: list[pd.DataFrame] = []
    diagnostics_parts: list[pd.DataFrame] = []
    coefficient_parts: list[pd.DataFrame] = []
    ic_parts: list[pd.DataFrame] = []
    by_horizon: dict[str, dict[str, Any]] = {}
    for horizon in pd.unique(work["horizon"]):
        rows = work[work["horizon"] == horizon]
        factor = rows[_KEYS].assign(factor_value=rows["pred"].to_numpy(dtype=np.float64))
        result = neutralize_factor_panel(factor, exposure_df, spec=spec)
        labels = rows[[*_KEYS, "target"]]
        evaluation = evaluate_neutralization(
            result, labels, target_col="target", min_observations=spec.min_observations
        )
        neutralized = rows.merge(
            result.panel[[*_KEYS, "factor_value", "neutralization_status"]],
            on=_KEYS,
            how="left",
            validate="one_to_one",
        )
        neutralized = neutralized.rename(columns={"pred": "pred_raw", "factor_value": "pred"})
        audit_parts.append(neutralized)

        horizon_key = str(horizon)
        diagnostics = result.daily_diagnostics.copy()
        diagnostics.insert(1, "horizon", horizon_key)
        diagnostics_parts.append(diagnostics)
        coefficients = result.coefficients.copy()
        if not coefficients.empty:
            coefficients.insert(1, "horizon", horizon_key)
        coefficient_parts.append(coefficients)
        ic_daily = evaluation.daily.copy()
        ic_daily.insert(1, "horizon", horizon_key)
        ic_parts.append(ic_daily)

        status_counts = neutralized["neutralization_status"].value_counts().to_dict()
        summary = {
            **result.summary,
            **evaluation.summary,
            "dropped_by_status": {
                str(key): int(value) for key, value in status_counts.items() if key != "ok"
            },
        }
        summary.update(
            _categorical_active_share(neutralized, exposure_df, spec=spec, top_k=active_share_top_k)
        )
        by_horizon[horizon_key] = summary

    audit = pd.concat(audit_parts, ignore_index=True)
    kept = audit[np.isfinite(pd.to_numeric(audit["pred"], errors="coerce"))]
    frame = kept.drop(columns=["pred_raw", "neutralization_status"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"Neutralization left no rows in the {split!r} prediction frame.")
    validate_prediction_frame(frame)
    ordered_columns = list(prediction_df.columns)
    frame = frame[ordered_columns]
    audit_columns = [
        *_KEYS,
        "horizon",
        "pred_raw",
        "pred",
        "target",
        "neutralization_status",
        *[
            c
            for c in audit.columns
            if c not in {*_KEYS, "horizon", "pred_raw", "pred", "target", "neutralization_status"}
        ],
    ]
    audit = audit[audit_columns].sort_values(["horizon", *_KEYS]).reset_index(drop=True)
    diagnostics_frame = pd.concat(diagnostics_parts, ignore_index=True)
    coefficients_frame = pd.concat(
        [part for part in coefficient_parts if not part.empty] or [pd.DataFrame()],
        ignore_index=True,
    )
    ic_frame = pd.concat(ic_parts, ignore_index=True)
    summary = {
        "split": split,
        "input_rows": int(len(audit)),
        "output_rows": int(len(frame)),
        "dropped_rows": int(len(audit) - len(frame)),
        "horizons": by_horizon,
    }
    return SplitNeutralization(
        split=split,
        frame=frame,
        audit_frame=audit,
        daily_diagnostics=diagnostics_frame,
        coefficients=coefficients_frame,
        ic_daily=ic_frame,
        summary=summary,
    )


def apply_eval_neutralization(
    prediction_frames: dict[str, pd.DataFrame],
    eval_cfg: dict[str, Any],
    *,
    logger: Any | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, SplitNeutralization], ExposureIdentity | None]:
    """Neutralize every loaded split when ``eval.neutralization.enabled`` is set.

    Returns the frames the rest of the stage should consume (unchanged when the
    stage is disabled), the per-split audit results and the content identity of the
    exposure slice that was used (both empty when disabled).

    The exposure panel is cut to the ``datetime, instrument`` keys the prediction
    frames actually carry before anything else happens; the digest is taken over
    exactly that slice, so it changes whenever an exposure value the regressions
    read changes and stays put when the file only grows outside the slice. A
    pinned ``eval.neutralization.exposure_digest`` that disagrees fails the stage.
    """
    neutralization_cfg = eval_cfg.get("neutralization", {}) or {}
    spec = validate_eval_neutralization_config(neutralization_cfg)
    if spec is None:
        return prediction_frames, {}, None
    exposure_columns = [item.column for item in spec.exposures]
    used_keys = (
        pd.concat([frame[_KEYS] for frame in prediction_frames.values()], ignore_index=True)
        .assign(
            datetime=lambda frame: pd.to_datetime(frame["datetime"]),
            instrument=lambda frame: frame["instrument"].astype(str).str.strip(),
        )
        .drop_duplicates()
    )
    exposure_df = load_exposure_panel(
        neutralization_cfg["exposure_panel_path"],
        columns=exposure_columns,
        start=used_keys["datetime"].min(),
        end=used_keys["datetime"].max(),
    )
    exposure_df["instrument"] = exposure_df["instrument"].astype(str).str.strip()
    exposure_df = exposure_df.merge(used_keys, on=_KEYS, how="inner").reset_index(drop=True)
    if exposure_df.empty:
        raise ValueError(
            "Neutralization exposure panel has no rows for the predicted keys in "
            f"[{used_keys['datetime'].min().date()}, {used_keys['datetime'].max().date()}]."
        )
    pinned = neutralization_cfg.get("exposure_digest")
    identity = ExposureIdentity(
        digest=exposure_panel_digest(exposure_df, columns=exposure_columns),
        rows=int(len(exposure_df)),
        pinned=str(pinned) if pinned else None,
    )
    if identity.pinned is not None and identity.pinned != identity.digest:
        raise ValueError(
            "Neutralization exposure content does not match eval.neutralization.exposure_digest: "
            f"pinned {identity.pinned}, observed {identity.digest} over {identity.rows} rows of "
            f"{neutralization_cfg['exposure_panel_path']}. The panel changed for the keys this "
            "run predicts; re-pin the digest only if the new exposures are intended."
        )
    if logger is not None:
        logger.info(
            "Neutralization exposure slice %s (%d rows, %s)",
            identity.digest,
            identity.rows,
            "pinned" if identity.pinned else "not pinned",
        )
    top_k = _resolve_active_share_top_k(eval_cfg)
    neutralized_frames: dict[str, pd.DataFrame] = {}
    results: dict[str, SplitNeutralization] = {}
    for split, frame in prediction_frames.items():
        result = neutralize_prediction_frame(
            frame, exposure_df, spec=spec, split=split, active_share_top_k=top_k
        )
        neutralized_frames[split] = result.frame
        results[split] = result
        if logger is not None:
            for horizon, summary in result.summary["horizons"].items():
                logger.info(
                    "Neutralized %s/%s: rows %d -> %d, RankIC %.4f -> %.4f "
                    "(t %.2f -> %.2f, retention %s)",
                    split,
                    horizon,
                    summary["input_rows"],
                    summary["output_rows"],
                    _as_float(summary.get("raw_rankic_mean")),
                    _as_float(summary.get("neutralized_rankic_mean")),
                    _as_float(summary.get("raw_rankic_t")),
                    _as_float(summary.get("neutralized_rankic_t")),
                    _format_ratio(summary.get("rankic_retention_ratio")),
                )
    return neutralized_frames, results, identity


def write_neutralization_artifacts(
    metrics_dir: Path,
    results: dict[str, SplitNeutralization],
    *,
    exposure_panel_path: str,
    spec_config: dict[str, Any],
    exposure_identity: ExposureIdentity,
) -> dict[str, Any]:
    """Persist per-split audit frames and return the manifest / metrics payload."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "enabled": True,
        "exposure_panel_path": str(exposure_panel_path),
        **exposure_identity.to_dict(),
        "exposures": [dict(item) for item in spec_config.get("exposures", [])],
        "min_observations": spec_config.get("min_observations"),
        "min_residual_dof": spec_config.get("min_residual_dof"),
        "missing_exposure_policy": spec_config.get("missing_exposure_policy"),
        "insufficient_policy": spec_config.get("insufficient_policy"),
        "splits": {},
        "artifacts": {},
    }
    for split, result in results.items():
        files = {
            "neutralized_predictions": metrics_dir / f"{split}_neutralized_predictions.parquet",
            "daily": metrics_dir / f"{split}_neutralization_daily.parquet",
            "coefficients": metrics_dir / f"{split}_neutralization_coefficients.parquet",
            "ic_daily": metrics_dir / f"{split}_neutralization_ic_daily.parquet",
        }
        result.audit_frame.to_parquet(files["neutralized_predictions"], index=False)
        result.daily_diagnostics.to_parquet(files["daily"], index=False)
        if not result.coefficients.empty:
            result.coefficients.to_parquet(files["coefficients"], index=False)
        else:
            files.pop("coefficients")
        result.ic_daily.to_parquet(files["ic_daily"], index=False)
        payload["splits"][split] = result.summary
        payload["artifacts"][split] = {name: str(path) for name, path in files.items()}
    return payload


def _resolve_active_share_top_k(eval_cfg: dict[str, Any]) -> int:
    construction = (eval_cfg.get("backtest", {}) or {}).get("construction", {}) or {}
    top_k = construction.get("top_k")
    try:
        value = int(top_k) if top_k is not None else _DEFAULT_ACTIVE_SHARE_TOP_K
    except (TypeError, ValueError):
        value = _DEFAULT_ACTIVE_SHARE_TOP_K
    return max(value, 1)


def _categorical_active_share(
    neutralized: pd.DataFrame,
    exposure_df: pd.DataFrame,
    *,
    spec: NeutralizationSpec,
    top_k: int,
) -> dict[str, Any]:
    """Top-k active share against the universe for each categorical exposure, raw vs neutralized.

    ``0.5 * sum_g |w_topk(g) - w_universe(g)|`` averaged over dates; the value a
    uniformly random top-k basket would score is reported next to it so "neutral"
    has a yardstick. Diagnostic only: it describes the signal's ranking, not the
    backtest's holdings.
    """
    categorical = [item for item in spec.exposures if item.kind == "categorical"]
    if not categorical:
        return {}
    exposure = exposure_df.copy()
    exposure["instrument"] = exposure["instrument"].astype(str).str.strip()
    merged = neutralized.merge(
        exposure[[*_KEYS, *[item.column for item in categorical]]],
        on=_KEYS,
        how="left",
        validate="one_to_one",
    )
    finite = merged[np.isfinite(pd.to_numeric(merged["pred"], errors="coerce"))]
    out: dict[str, Any] = {"active_share_top_k": int(top_k)}
    for item in categorical:
        column = item.column
        universe = finite.dropna(subset=[column])
        if universe.empty:
            continue
        counts = universe.groupby("datetime").size()
        universe_weights = universe.groupby(["datetime", column]).size().div(counts, level=0)
        shares = {}
        for label, score in (("raw", "pred_raw"), ("neutralized", "pred")):
            ranks = universe.groupby("datetime")[score].rank(ascending=False, method="first")
            top = universe[ranks <= top_k]
            top_weights = (
                top.groupby(["datetime", column])
                .size()
                .div(top.groupby("datetime").size(), level=0)
            )
            both = pd.concat(
                [top_weights.rename("top"), universe_weights.rename("universe")], axis=1
            ).fillna(0.0)
            daily = (both["top"] - both["universe"]).abs().groupby(level=0).sum() * 0.5
            shares[label] = float(daily.mean()) if not daily.empty else None
        baseline = _random_basket_active_share(universe, column=column, top_k=int(top_k))
        out[f"{item.name}_active_share_raw"] = shares.get("raw")
        out[f"{item.name}_active_share_neutralized"] = shares.get("neutralized")
        out[f"{item.name}_active_share_random_baseline"] = baseline["mean"]
        out[f"{item.name}_active_share_random_p05"] = baseline["p05"]
        out[f"{item.name}_active_share_random_p95"] = baseline["p95"]
        neutralized_share = shares.get("neutralized")
        out[f"{item.name}_active_share_neutralized_below_random_share"] = (
            float(np.mean(baseline["draws"] >= neutralized_share))
            if neutralized_share is not None and baseline["draws"].size
            else None
        )
    return out


def _random_basket_active_share(
    universe: pd.DataFrame,
    *,
    column: str,
    top_k: int,
    n_draws: int = _RANDOM_BASKET_DRAWS,
    seed: int = _RANDOM_BASKET_SEED,
) -> dict[str, Any]:
    """Date-averaged active share of uniformly random top-k baskets, drawn without replacement.

    Each date draws ``n_draws`` baskets of ``min(top_k, N)`` names from that date's
    own universe (its real category mix), so there is no multinomial / finite-
    population approximation. ``draws`` holds the date-averaged value per draw;
    ``p05`` / ``p95`` bound what a random basket scores over the same dates.
    """
    rng = np.random.default_rng(seed)
    per_date: list[np.ndarray] = []
    for _, group in universe.groupby("datetime", sort=True):
        codes, _ = pd.factorize(group[column], sort=True)
        n_names = len(codes)
        k = min(int(top_k), n_names)
        if k <= 0:
            continue
        n_groups = int(codes.max()) + 1
        weights = np.bincount(codes, minlength=n_groups) / n_names
        if k == n_names:
            per_date.append(np.zeros(n_draws))
            continue
        picks = np.argpartition(rng.random((n_draws, n_names)), k - 1, axis=1)[:, :k]
        offsets = codes[picks] + n_groups * np.arange(n_draws)[:, None]
        counts = np.bincount(offsets.ravel(), minlength=n_groups * n_draws)
        basket = counts.reshape(n_draws, n_groups) / k
        per_date.append(0.5 * np.abs(basket - weights).sum(axis=1))
    if not per_date:
        return {"mean": None, "p05": None, "p95": None, "draws": np.empty(0)}
    draws = np.vstack(per_date).mean(axis=0)
    return {
        "mean": float(draws.mean()),
        "p05": float(np.quantile(draws, 0.05)),
        "p95": float(np.quantile(draws, 0.95)),
        "draws": draws,
    }


def _as_float(value: Any) -> float:
    try:
        return float(value) if value is not None else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _format_ratio(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


__all__ = [
    "ExposureIdentity",
    "SplitNeutralization",
    "apply_eval_neutralization",
    "load_exposure_panel",
    "neutralize_prediction_frame",
    "write_neutralization_artifacts",
]
