"""Observed-history matrix primitives for frame materialization.

The public expression evaluator still owns routing and policy.  This module
only provides the shared ``[instrument, date]`` value representation and the
first fp64 rolling primitives, so a future matrix frame subtree has one
correct implementation to call instead of importing benchmark prototypes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..panel import PanelDomain, PanelValue

_DEFAULT_ROLLING_WINDOW_WORKSPACE_BYTES = 32 * 1024 * 1024


def matrix_rolling_sum(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Compute a rolling sum over each instrument's actual observation rows."""
    return _matrix_rolling(source, window, min_periods=min_periods, mean=False)


def matrix_rolling_mean(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Compute a rolling mean over each instrument's actual observation rows."""
    return _matrix_rolling(source, window, min_periods=min_periods, mean=True)


def matrix_rolling_product(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
    workspace_bytes: int = _DEFAULT_ROLLING_WINDOW_WORKSPACE_BYTES,
) -> PanelValue:
    """Compute a rolling product over finite observed-history values."""
    _validate_window(window, min_periods)
    if workspace_bytes <= 0:
        raise ValueError(f"workspace_bytes must be positive, got {workspace_bytes!r}.")
    packed = pack_observed_history(source)
    valid = np.isfinite(packed)
    sanitized = np.where(valid, packed, np.nan)
    counts = _rolling_cumsum(valid.astype(np.float64), window)
    out = np.full(packed.shape, np.nan, dtype=np.float64)

    leading_columns = min(window - 1, packed.shape[1])
    for end in range(leading_columns):
        eligible = counts[:, end] >= min_periods
        with np.errstate(over="ignore", invalid="ignore"):
            reduced = np.nanprod(sanitized[:, : end + 1], axis=1)
        out[eligible, end] = reduced[eligible]

    if packed.shape[1] >= window:
        # nanprod replaces NaNs in a window-sized copy; keep that temporary and
        # its boolean mask within the shared rolling workspace budget.
        output_columns = packed.shape[1] - window + 1
        chunk_rows = _rolling_window_chunk_rows(
            packed.shape[0],
            output_columns,
            window,
            workspace_bytes,
            window_workspace_bytes_per_element=(
                np.dtype(np.float64).itemsize + np.dtype(np.bool_).itemsize
            ),
        )
        for row_start in range(0, packed.shape[0], chunk_rows):
            row_stop = min(row_start + chunk_rows, packed.shape[0])
            windows = np.lib.stride_tricks.sliding_window_view(
                sanitized[row_start:row_stop],
                window,
                axis=1,
            )
            eligible = counts[row_start:row_stop, window - 1 :] >= min_periods
            with np.errstate(over="ignore", invalid="ignore"):
                reduced = np.nanprod(windows, axis=-1)
            target = out[row_start:row_stop, window - 1 :]
            target[eligible] = reduced[eligible]
    return panel_value_from_packed_history(source.domain, out)


def matrix_linear_decay(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Compute a linearly weighted rolling sum normalized by the full window.

    A factual prefix of length k receives weights 1..k while the denominator
    remains sum(1..window). This pins the AlphaLoop/GTJA warm-up convention
    instead of silently turning a partial window into WMA.

    Missing factual observations follow the run-wide skip_available policy:
    their value and positional weight are excluded. Positions before the
    instrument's observed-history boundary are not factual missing values, so
    their unused weight remains in the full-window denominator.
    """
    _validate_window(window, min_periods)
    packed = pack_observed_history(source)
    valid = np.isfinite(packed)
    filled = np.where(valid, packed, 0.0)
    counts = _rolling_cumsum(valid.astype(np.float64), window)
    weighted_values = _rolling_linear_sum(filled, window)
    weighted_valid = _rolling_linear_sum(valid.astype(np.float64), window)

    widths = np.minimum(np.arange(1, packed.shape[1] + 1, dtype=np.float64), float(window))
    factual_weight = widths * (widths + 1.0) / 2.0
    full_weight = float(window * (window + 1)) / 2.0
    denominators = full_weight - factual_weight[None, :] + weighted_valid

    out = np.full(packed.shape, np.nan, dtype=np.float64)
    eligible = (counts >= min_periods) & (denominators > 0.0)
    np.divide(weighted_values, denominators, out=out, where=eligible)
    return panel_value_from_packed_history(source.domain, out)


def matrix_wilder_rma(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Compute Wilder's moving average with a full-window arithmetic seed.

    Missing observations do not update the recursive state. The result remains
    missing at that key, while later finite values resume from the last state;
    output eligibility still follows the run-wide rolling min-periods policy.
    """
    _validate_window(window, min_periods)
    packed = pack_observed_history(source)
    valid = np.isfinite(packed)
    rolling_counts = _rolling_cumsum(valid.astype(np.float64), window)
    out = np.full(packed.shape, np.nan, dtype=np.float64)
    seed_sums = np.zeros(packed.shape[0], dtype=np.float64)
    seed_counts = np.zeros(packed.shape[0], dtype=np.int64)
    state = np.full(packed.shape[0], np.nan, dtype=np.float64)
    seeded = np.zeros(packed.shape[0], dtype=bool)

    for column in range(packed.shape[1]):
        column_valid = valid[:, column]
        values = packed[:, column]
        accumulating = column_valid & ~seeded
        seed_sums[accumulating] += values[accumulating]
        seed_counts[accumulating] += 1
        newly_seeded = accumulating & (seed_counts == window)
        state[newly_seeded] = seed_sums[newly_seeded] / float(window)
        seeded[newly_seeded] = True

        updating = column_valid & seeded & ~newly_seeded
        state[updating] = (state[updating] * float(window - 1) + values[updating]) / float(window)
        eligible = column_valid & seeded & (rolling_counts[:, column] >= min_periods)
        out[eligible, column] = state[eligible]

    return panel_value_from_packed_history(source.domain, out)


def _validate_smoothing_numerator(window: int, numerator: int) -> None:
    if numerator <= 0 or numerator > window:
        raise ValueError(
            f"smoothing numerator must be in [1, window], got {numerator!r} for window {window!r}."
        )


def matrix_smoothed_moving_average(
    source: PanelValue,
    window: int,
    numerator: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Compute the canonical smoothed moving average with ``alpha = numerator / window``.

    Implements the Tongdaxin / GTJA convention that the source formula language
    names ``SMA(X, N, M)``: the recursion ``Y_t = (m * X_t + (n - m) * Y_{t-1}) / n``
    seeded by the first observed value, i.e. exactly pandas'
    ``ewm(alpha=numerator / window, adjust=False)``.

    Note this is **not** the Wilder seeding used by :func:`matrix_wilder_rma`.
    The two share a recursion form but not a seed, because they are different
    named conventions; ``SMA(x, n, 1)`` is deliberately not ``RMA(x, n)``.

    Missing observations do not advance the recursive state; the result stays
    missing at that key and later finite values resume from the retained state.
    Output eligibility still follows the run-wide rolling min-periods policy.
    """
    _validate_window(window, min_periods)
    _validate_smoothing_numerator(window, numerator)
    packed = pack_observed_history(source)
    valid = np.isfinite(packed)
    rolling_counts = _rolling_cumsum(valid.astype(np.float64), window)
    out = np.full(packed.shape, np.nan, dtype=np.float64)
    state = np.full(packed.shape[0], np.nan, dtype=np.float64)
    seeded = np.zeros(packed.shape[0], dtype=bool)
    retained = float(window - numerator)

    for column in range(packed.shape[1]):
        column_valid = valid[:, column]
        values = packed[:, column]
        newly_seeded = column_valid & ~seeded
        state[newly_seeded] = values[newly_seeded]
        seeded[newly_seeded] = True

        updating = column_valid & ~newly_seeded
        state[updating] = (
            state[updating] * retained + float(numerator) * values[updating]
        ) / float(window)
        eligible = column_valid & (rolling_counts[:, column] >= min_periods)
        out[eligible, column] = state[eligible]

    return panel_value_from_packed_history(source.domain, out)


def matrix_ewm_adjusted(
    source: PanelValue,
    window: int,
    numerator: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Compute the adjusted exponentially weighted mean with ``alpha = numerator / window``.

    Reproduces the pandas / DolphinDB weighting convention used by the AlphaLoop
    ``function_lib`` and gtja191 reference implementations (``adjust=True``,
    ``ignore_na=False``): a missing observation contributes no value but still
    decays the accumulated weights by one position.

    This compatibility variant also reproduces pandas' output at missing rows:
    once ``min_periods`` has been met, the current weighted average remains
    visible while both accumulated terms decay by the same factor. EWM
    eligibility is cumulative rather than rolling, matching pandas semantics;
    a later gap therefore cannot make an already-qualified series ineligible.
    """
    _validate_window(window, min_periods)
    _validate_smoothing_numerator(window, numerator)
    packed = pack_observed_history(source)
    valid = np.isfinite(packed)
    out = np.full(packed.shape, np.nan, dtype=np.float64)
    decay = 1.0 - float(numerator) / float(window)
    weighted_sums = np.zeros(packed.shape[0], dtype=np.float64)
    weights = np.zeros(packed.shape[0], dtype=np.float64)
    observed_counts = np.zeros(packed.shape[0], dtype=np.int64)

    for column in range(packed.shape[1]):
        column_valid = valid[:, column]
        values = packed[:, column]
        weighted_sums *= decay
        weights *= decay
        weighted_sums[column_valid] += values[column_valid]
        weights[column_valid] += 1.0
        observed_counts += column_valid
        eligible = (weights > 0.0) & (observed_counts >= min_periods)
        out[eligible, column] = weighted_sums[eligible] / weights[eligible]

    return panel_value_from_packed_history(source.domain, out)


def matrix_rolling_var(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Compute sample rolling variance over each instrument's observed history."""
    return _matrix_rolling(source, window, min_periods=min_periods, operation="var")


def matrix_rolling_std(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Compute sample rolling standard deviation over observed history."""
    return _matrix_rolling(source, window, min_periods=min_periods, operation="std")


def matrix_rolling_zscore(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Standardize each value from one stable rolling-moment summary."""
    _validate_window(window, min_periods)
    packed = pack_observed_history(source)
    valid = np.isfinite(packed)
    counts, _, current_deltas, current_moments = _rolling_bounded_statistics(
        packed,
        valid,
        window,
        include_current_statistics=True,
    )
    if current_deltas is None or current_moments is None:  # pragma: no cover - invariant
        raise RuntimeError("Rolling z-score requires current-centered statistics.")
    eligible = (counts >= min_periods) & (counts > 1.0) & valid
    variance = _rolling_sample_variance(
        current_moments,
        counts,
        eligible,
        standard_deviation=False,
    )
    standard_deviation = np.sqrt(variance)
    out = np.full(packed.shape, np.nan, dtype=np.float64)
    np.divide(
        current_deltas,
        standard_deviation,
        out=out,
        where=eligible & (standard_deviation > 0.0),
    )
    return panel_value_from_packed_history(source.domain, out)


def matrix_rolling_max(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Compute rolling maxima without materializing O(window) views."""
    return _matrix_rolling(source, window, min_periods=min_periods, operation="max")


def matrix_rolling_min(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Compute rolling minima without materializing O(window) views."""
    return _matrix_rolling(source, window, min_periods=min_periods, operation="min")


def matrix_rolling_argmax(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Return zero-based periods since the oldest rolling maximum."""
    return _matrix_rolling(source, window, min_periods=min_periods, operation="argmax")


def matrix_rolling_argmin(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Return zero-based periods since the oldest rolling minimum."""
    return _matrix_rolling(source, window, min_periods=min_periods, operation="argmin")


def matrix_rolling_argmax_from_start(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Return the one-based position of the oldest rolling maximum from the window start."""
    return _matrix_rolling_arg_position_from_start(
        source, window, min_periods=min_periods, maximum=True
    )


def matrix_rolling_argmin_from_start(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Return the one-based position of the oldest rolling minimum from the window start."""
    return _matrix_rolling_arg_position_from_start(
        source, window, min_periods=min_periods, maximum=False
    )


def _matrix_rolling_arg_position_from_start(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
    maximum: bool,
) -> PanelValue:
    """Count the extreme's position from the oldest row of the window actually used.

    The window holds ``min(window, rows observed so far)`` rows, so a short
    window admitted by the run policy is counted from its own first row rather
    than from a virtual row ``window - 1`` periods back. That keeps the value
    in ``1..rows`` and makes ``rows - TS_ARGMAX`` exact for every window length,
    where ``window - TS_ARGMAX`` is only exact once the window is full.
    """
    _validate_window(window, min_periods)
    packed = pack_observed_history(source)
    periods_since = _rolling_dense(
        packed,
        window,
        min_periods=min_periods,
        mean=False,
        operation="argmax" if maximum else "argmin",
    )
    rows_in_window = np.minimum(
        np.arange(1.0, packed.shape[1] + 1.0, dtype=np.float64),
        float(window),
    )
    return panel_value_from_packed_history(source.domain, rows_in_window[None, :] - periods_since)


def matrix_sequence_rolling(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
    operation: str,
) -> PanelValue:
    """Roll against observed-row ordinals using stable centered moments."""
    _validate_window(window, min_periods)
    if operation not in {"corr", "cov"}:
        raise ValueError(f"Unsupported sequence rolling operation: {operation!r}.")
    packed = pack_observed_history(source)
    out = np.full(packed.shape, np.nan, dtype=np.float64)
    positions = np.arange(1.0, float(window) + 1.0, dtype=np.float64)
    required = max(min_periods, 2)

    # Work one instrument at a time: every row still evaluates all windows in
    # one strided matrix operation, while peak workspace stays O(dates * window).
    for row, values in enumerate(packed):
        padded = np.pad(values, (window - 1, 0), constant_values=np.nan)
        windows = np.lib.stride_tricks.sliding_window_view(padded, window)
        valid = ~np.isnan(windows)
        counts = np.count_nonzero(valid, axis=1)
        eligible = counts >= required
        if not np.any(eligible):
            continue

        x_means = np.full(len(values), np.nan, dtype=np.float64)
        y_means = np.full(len(values), np.nan, dtype=np.float64)
        np.divide(
            np.sum(np.where(valid, windows, 0.0), axis=1),
            counts,
            out=x_means,
            where=counts > 0,
        )
        np.divide(
            np.sum(valid * positions[None, :], axis=1),
            counts,
            out=y_means,
            where=counts > 0,
        )
        x_centered = np.where(valid, windows - x_means[:, None], 0.0)
        y_centered = np.where(valid, positions[None, :] - y_means[:, None], 0.0)
        if operation == "cov":
            centered = np.stack((x_centered, y_centered), axis=1)
            cross = (centered @ np.swapaxes(centered, 1, 2))[:, 0, 1]
            np.divide(cross, counts - 1, out=out[row], where=eligible)
            continue
        cross = np.sum(x_centered * y_centered, axis=1)
        x_ss = np.sum(x_centered**2, axis=1)
        y_ss = np.sum(y_centered**2, axis=1)
        denominator = np.sqrt(x_ss * y_ss)
        np.divide(cross, denominator, out=out[row], where=eligible & (denominator > 0.0))

    return panel_value_from_packed_history(source.domain, out)


def matrix_pair_regression(
    dependent: PanelValue,
    independent: PanelValue,
    window: int,
    *,
    min_periods: int,
    operation: str,
) -> PanelValue:
    """Compute rolling OLS slope or current-point residual with an intercept."""
    if dependent.domain is not independent.domain:
        raise RuntimeError("Regression operands must be aligned before kernel dispatch.")
    dependent_values = pack_observed_history(dependent)
    independent_values = pack_observed_history(independent)
    result = _rolling_regression_values(
        dependent_values,
        independent_values,
        window,
        min_periods=min_periods,
        operation=operation,
    )
    return panel_value_from_packed_history(dependent.domain, result)


def matrix_sequence_regression(
    dependent: PanelValue,
    window: int,
    *,
    min_periods: int,
    operation: str,
) -> PanelValue:
    """Regress each observed history against fixed within-window ordinals."""
    dependent_values = pack_observed_history(dependent)
    result = _rolling_regression_values(
        dependent_values,
        None,
        window,
        min_periods=min_periods,
        operation=operation,
    )
    return panel_value_from_packed_history(dependent.domain, result)


def _rolling_regression_values(
    dependent: np.ndarray,
    independent: np.ndarray | None,
    window: int,
    *,
    min_periods: int,
    operation: str,
) -> np.ndarray:
    _validate_window(window, min_periods)
    if operation not in {"beta", "residual", "rsquare"}:
        raise ValueError(f"Unsupported regression operation: {operation!r}.")
    if independent is not None and independent.shape != dependent.shape:
        raise ValueError("Regression inputs must have identical shapes.")

    output = np.full(dependent.shape, np.nan, dtype=np.float64)
    positions = np.arange(1.0, float(window) + 1.0, dtype=np.float64)
    required = max(min_periods, 2)
    for row, dependent_row in enumerate(dependent):
        dependent_padded = np.pad(dependent_row, (window - 1, 0), constant_values=np.nan)
        dependent_windows = np.lib.stride_tricks.sliding_window_view(
            dependent_padded,
            window,
        )
        if independent is None:
            independent_windows = np.broadcast_to(positions, dependent_windows.shape)
            current_independent = np.full(dependent_row.shape, float(window))
        else:
            independent_row = independent[row]
            independent_padded = np.pad(
                independent_row,
                (window - 1, 0),
                constant_values=np.nan,
            )
            independent_windows = np.lib.stride_tricks.sliding_window_view(
                independent_padded,
                window,
            )
            current_independent = independent_row

        valid = np.isfinite(dependent_windows) & np.isfinite(independent_windows)
        counts = np.count_nonzero(valid, axis=1)
        eligible = counts >= required
        if not np.any(eligible):
            continue
        dependent_sums = np.sum(np.where(valid, dependent_windows, 0.0), axis=1)
        independent_sums = np.sum(np.where(valid, independent_windows, 0.0), axis=1)
        dependent_means = np.divide(
            dependent_sums,
            counts,
            out=np.zeros_like(dependent_sums),
            where=counts > 0,
        )
        independent_means = np.divide(
            independent_sums,
            counts,
            out=np.zeros_like(independent_sums),
            where=counts > 0,
        )
        dependent_centered = np.where(
            valid,
            dependent_windows - dependent_means[:, None],
            0.0,
        )
        independent_centered = np.where(
            valid,
            independent_windows - independent_means[:, None],
            0.0,
        )
        cross = np.sum(dependent_centered * independent_centered, axis=1)
        independent_ss = np.sum(independent_centered**2, axis=1)
        estimable = eligible & (independent_ss > 0.0)
        beta = np.full(dependent_row.shape, np.nan, dtype=np.float64)
        np.divide(cross, independent_ss, out=beta, where=estimable)
        if operation == "beta":
            output[row] = beta
            continue
        if operation == "rsquare":
            dependent_ss = np.sum(dependent_centered**2, axis=1)
            denominator = independent_ss * dependent_ss
            # Qlib masks near-constant dependent windows in addition to
            # the mathematical zero-variance case.
            dependent_std = np.sqrt(
                np.divide(
                    dependent_ss,
                    np.maximum(counts - 1, 1),
                    out=np.zeros_like(dependent_ss),
                    where=counts > 1,
                )
            )
            non_constant = ~np.isclose(dependent_std, 0.0, atol=2e-05)
            output[row] = np.nan
            np.divide(
                cross**2,
                denominator,
                out=output[row],
                where=estimable & (dependent_ss > 0.0) & non_constant,
            )
            continue
        intercept = dependent_means - beta * independent_means
        current_valid = np.isfinite(dependent_row) & np.isfinite(current_independent)
        residual_eligible = estimable & current_valid
        output[row, residual_eligible] = dependent_row[residual_eligible] - (
            beta[residual_eligible] * current_independent[residual_eligible]
            + intercept[residual_eligible]
        )
    return output


def matrix_cross_sectional_rank(source: PanelValue) -> PanelValue:
    """Percentile-rank each date across its observed instrument values.

    The current frame route delegates ties, infinities, and missing values to
    ``Series.rank(pct=True, method="average")``.  Keeping the same pandas rank
    implementation on the matrix's date-major view preserves that contract
    while avoiding long-frame group construction and per-date broadcast work.
    """
    ranked = pd.DataFrame(source.values.T, copy=False).rank(axis=1, pct=True, method="average")
    return PanelValue(source.domain, ranked.to_numpy(dtype=np.float64).T)


def matrix_cross_sectional_mean(source: PanelValue) -> PanelValue:
    """Broadcast each date's mean to every factual key on that date."""
    date_major = pd.DataFrame(source.values.T, copy=False)
    mean = date_major.mean(axis=1).to_numpy(dtype=np.float64)
    values = np.broadcast_to(mean[None, :], source.values.shape).copy()
    values[~source.observation_mask] = np.nan
    return PanelValue(source.domain, values)


def matrix_cross_sectional_group_demean(source: PanelValue, codes: np.ndarray) -> PanelValue:
    """Subtract each (date, group) mean of finite values from its members.

    ``codes`` has the shape of ``source.values`` and holds non-negative integer
    group codes, NaN where the group is unknown.  A member contributes to and
    receives its group mean only when both its value and its code are known,
    so a group of one yields exactly 0 and unknown groups stay missing.
    """
    values = source.values
    if codes.shape != values.shape:
        raise ValueError(
            f"group codes shape {codes.shape!r} does not match values {values.shape!r}."
        )
    eligible = np.isfinite(values) & np.isfinite(codes) & source.observation_mask
    output = np.full(values.shape, np.nan, dtype=np.float64)
    if not eligible.any():
        return PanelValue(source.domain, output)
    rows, columns = np.nonzero(eligible)
    group = codes[rows, columns].astype(np.int64)
    num_groups = int(group.max()) + 1
    # One flat (date, group) bucket per cell keeps this a pair of bincounts.
    bucket = columns.astype(np.int64) * num_groups + group
    num_buckets = values.shape[1] * num_groups
    member_values = values[rows, columns]
    sums = np.bincount(bucket, weights=member_values, minlength=num_buckets)
    counts = np.bincount(bucket, minlength=num_buckets)
    output[rows, columns] = member_values - sums[bucket] / counts[bucket]
    return PanelValue(source.domain, output)


def matrix_cross_sectional_quantile(source: PanelValue, quantile: float) -> PanelValue:
    """Broadcast each date's linearly interpolated quantile to its factual keys."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {quantile!r}.")
    date_major = pd.DataFrame(source.values.T, copy=False)
    reduced = date_major.quantile(quantile, axis=1, interpolation="linear").to_numpy(
        dtype=np.float64
    )
    values = np.broadcast_to(reduced[None, :], source.values.shape).copy()
    values[~source.observation_mask] = np.nan
    return PanelValue(source.domain, values)


def matrix_cross_sectional_median(source: PanelValue) -> PanelValue:
    """Broadcast each date's median to every factual key on that date."""
    date_major = pd.DataFrame(source.values.T, copy=False)
    reduced = date_major.median(axis=1, skipna=True).to_numpy(dtype=np.float64)
    values = np.broadcast_to(reduced[None, :], source.values.shape).copy()
    values[~source.observation_mask] = np.nan
    return PanelValue(source.domain, values)


def matrix_cross_sectional_scale(source: PanelValue, target_sum: float = 1.0) -> PanelValue:
    """Scale each date so the finite absolute values sum to ``target_sum``."""
    if not np.isfinite(target_sum):
        raise ValueError(f"target_sum must be finite, got {target_sum!r}.")
    denominators = np.nansum(np.abs(source.values), axis=0)
    values = np.full(source.values.shape, np.nan, dtype=np.float64)
    np.divide(
        source.values * target_sum,
        denominators[None, :],
        out=values,
        where=denominators[None, :] != 0.0,
    )
    values[~source.observation_mask] = np.nan
    return PanelValue(source.domain, values)


def matrix_cross_sectional_skew(source: PanelValue, *, bias: bool) -> PanelValue:
    """Broadcast each date's sample or biased skewness to its factual keys."""
    if bias:
        raw = source.values
        valid = ~np.isnan(raw)
        counts = np.count_nonzero(valid, axis=0)
        means = np.full(raw.shape[1], np.nan, dtype=np.float64)
        np.divide(np.nansum(raw, axis=0), counts, out=means, where=counts > 0)
        centered = np.where(valid, raw - means[None, :], np.nan)
        second = np.full(raw.shape[1], np.nan, dtype=np.float64)
        third = np.full(raw.shape[1], np.nan, dtype=np.float64)
        np.divide(np.nansum(centered**2, axis=0), counts, out=second, where=counts > 0)
        np.divide(np.nansum(centered**3, axis=0), counts, out=third, where=counts > 0)
        reduced = np.full(raw.shape[1], np.nan, dtype=np.float64)
        precision_loss = second <= (np.finfo(np.float64).eps * means) ** 2
        eligible = (counts >= 3) & ~precision_loss
        np.divide(third, second**1.5, out=reduced, where=eligible)
    else:
        reduced = (
            pd.DataFrame(source.values, copy=False)
            .skew(axis=0, skipna=True)
            .to_numpy(dtype=np.float64)
        )
    values = np.broadcast_to(reduced[None, :], source.values.shape).copy()
    values[~source.observation_mask] = np.nan
    return PanelValue(source.domain, values)


def matrix_cross_sectional_kurtosis(source: PanelValue, *, bias: bool) -> PanelValue:
    """Broadcast each date's unbiased or biased Fisher excess kurtosis."""
    if bias:
        raw = source.values
        valid = ~np.isnan(raw)
        counts = np.count_nonzero(valid, axis=0)
        means = np.full(raw.shape[1], np.nan, dtype=np.float64)
        np.divide(np.nansum(raw, axis=0), counts, out=means, where=counts > 0)
        centered = np.where(valid, raw - means[None, :], np.nan)
        second = np.full(raw.shape[1], np.nan, dtype=np.float64)
        fourth = np.full(raw.shape[1], np.nan, dtype=np.float64)
        np.divide(np.nansum(centered**2, axis=0), counts, out=second, where=counts > 0)
        np.divide(np.nansum(centered**4, axis=0), counts, out=fourth, where=counts > 0)
        reduced = np.full(raw.shape[1], np.nan, dtype=np.float64)
        precision_loss = second <= (np.finfo(np.float64).eps * means) ** 2
        eligible = (counts >= 4) & ~precision_loss
        np.divide(fourth, second**2, out=reduced, where=eligible)
        reduced[eligible] -= 3.0
    else:
        reduced = (
            pd.DataFrame(source.values, copy=False)
            .kurt(axis=0, skipna=True)
            .to_numpy(dtype=np.float64)
        )
    values = np.broadcast_to(reduced[None, :], source.values.shape).copy()
    values[~source.observation_mask] = np.nan
    return PanelValue(source.domain, values)


def matrix_cross_sectional_std(source: PanelValue, *, ddof: int) -> PanelValue:
    """Broadcast each date's standard deviation to every factual key."""
    if ddof not in {0, 1}:
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}.")
    date_major = pd.DataFrame(source.values.T, copy=False)
    std = date_major.std(axis=1, ddof=ddof).to_numpy(dtype=np.float64)
    values = np.broadcast_to(std[None, :], source.values.shape).copy()
    values[~source.observation_mask] = np.nan
    return PanelValue(source.domain, values)


def matrix_cross_sectional_zscore(
    source: PanelValue,
    *,
    ddof: int = 1,
) -> PanelValue:
    """Standardize each date on the date-major matrix without long groupby work."""
    if ddof not in {0, 1}:
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}.")
    date_major = pd.DataFrame(source.values.T, copy=False)
    mean = date_major.mean(axis=1).to_numpy(dtype=np.float64)
    std = date_major.std(axis=1, ddof=ddof).to_numpy(dtype=np.float64)
    constant = date_major.min(axis=1).to_numpy() == date_major.max(axis=1).to_numpy()
    std[constant] = 0.0
    out = np.full(source.values.shape, np.nan, dtype=np.float64)
    np.divide(
        source.values - mean[None, :],
        std[None, :],
        out=out,
        where=std[None, :] > 0.0,
    )
    return PanelValue(source.domain, out)


def matrix_delay(source: PanelValue, periods: int) -> PanelValue:
    """Lag values by actual observation count rather than global calendar rows."""
    if periods < 0:
        raise ValueError(f"periods must be non-negative, got {periods!r}.")
    packed = pack_observed_history(source)
    out = np.full(packed.shape, np.nan, dtype=np.float64)
    if periods == 0:
        out[:] = packed
    elif packed.shape[1] > periods:
        out[:, periods:] = packed[:, :-periods]
    return panel_value_from_packed_history(source.domain, out)


def rolling_median_mad_values(
    values: np.ndarray,
    window: int,
    *,
    min_periods: int,
    workspace_bytes: int = _DEFAULT_ROLLING_WINDOW_WORKSPACE_BYTES,
) -> np.ndarray:
    """Compute median(abs(x - median(x))) over valid rolling members.

    Window availability follows the run-wide min-periods policy. Missing members
    occupy factual-row slots but do not enter either median reduction.
    """
    _validate_window(window, min_periods)
    if workspace_bytes <= 0:
        raise ValueError(f"workspace_bytes must be positive, got {workspace_bytes!r}.")
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"values must be two-dimensional, got shape {matrix.shape!r}.")

    # Pandas rolling callbacks receive both infinities and NaNs as missing.
    sanitized = np.where(np.isfinite(matrix), matrix, np.nan)
    out = np.full(matrix.shape, np.nan, dtype=np.float64)
    leading_columns = min(window - 1, matrix.shape[1])
    for end in range(leading_columns):
        out[:, end] = _reduce_rolling_median_mad(
            sanitized[:, : end + 1],
            min_periods=min_periods,
        )

    if matrix.shape[1] < window:
        return out

    output_columns = matrix.shape[1] - window + 1
    chunk_rows = _rolling_window_chunk_rows(
        matrix.shape[0],
        output_columns,
        window,
        workspace_bytes,
        window_workspace_bytes_per_element=np.dtype(np.float64).itemsize * 3,
    )
    for row_start in range(0, matrix.shape[0], chunk_rows):
        row_stop = min(row_start + chunk_rows, matrix.shape[0])
        windows = np.lib.stride_tricks.sliding_window_view(
            sanitized[row_start:row_stop],
            window,
            axis=1,
        )
        out[row_start:row_stop, window - 1 :] = _reduce_rolling_median_mad(
            windows,
            min_periods=min_periods,
        )
    return out


def _rolling_window_chunk_rows(
    rows: int,
    output_columns: int,
    window: int,
    workspace_bytes: int,
    *,
    window_workspace_bytes_per_element: int,
) -> int:
    if rows == 0:
        return 1
    # Callers account for their window-sized temporaries; every reduction also
    # reserves one float result and one platform-sized count per output cell.
    bytes_per_row = max(
        1,
        output_columns * window * window_workspace_bytes_per_element
        + output_columns * (np.dtype(np.float64).itemsize + np.dtype(np.intp).itemsize),
    )
    return max(1, min(rows, workspace_bytes // bytes_per_row))


def _reduce_rolling_median_mad(
    windows: np.ndarray,
    *,
    min_periods: int,
) -> np.ndarray:
    counts = np.count_nonzero(~np.isnan(windows), axis=-1)
    eligible = counts >= min_periods
    output = np.full(counts.shape, np.nan, dtype=np.float64)
    if not np.any(eligible):
        return output

    incomplete = eligible & (counts < windows.shape[-1])
    incomplete_count = int(np.count_nonzero(incomplete))
    # Keep the common sparse-gap case on NumPy's faster median path and repair
    # only incomplete eligible windows. Dense gaps use one nanmedian pass below.
    if incomplete_count <= eligible.size // 4:
        medians = np.median(windows, axis=-1)
        output = np.asarray(
            np.median(np.abs(windows - medians[..., None]), axis=-1),
            dtype=np.float64,
        )
        output[~eligible] = np.nan
        if incomplete_count == 0:
            return output
        incomplete_windows = windows[incomplete]
        incomplete_medians = np.nanmedian(incomplete_windows, axis=-1)
        incomplete_deviations = np.abs(incomplete_windows - incomplete_medians[:, None])
        output[incomplete] = np.nanmedian(incomplete_deviations, axis=-1)
        return output

    eligible_windows = windows[eligible]
    medians = np.nanmedian(eligible_windows, axis=-1)
    deviations = np.abs(eligible_windows - medians[:, None])
    output[eligible] = np.nanmedian(deviations, axis=-1)
    return output


def pack_observed_history(source: PanelValue) -> np.ndarray:
    """Gather factual per-instrument histories into one padded dense matrix."""
    layout = source.domain.observed_history_layout
    if layout.is_dense:
        return source.values
    positions = layout.packed_positions
    if positions is None or positions.shape[1] == 0:
        shape = positions.shape if positions is not None else source.values.shape
        return np.empty(shape, dtype=np.float64)
    packed_mask = layout.packed_mask
    assert packed_mask is not None
    safe_positions = np.maximum(positions, 0)
    packed = source.values.ravel()[safe_positions].copy()
    packed[~packed_mask] = np.nan
    return packed


def panel_value_from_packed_history(
    domain: PanelDomain,
    packed_values: np.ndarray,
) -> PanelValue:
    """Scatter one packed history matrix back to its factual panel domain."""
    layout = domain.observed_history_layout
    packed = np.asarray(packed_values, dtype=np.float64)
    expected_shape = (domain.shape[0], layout.max_length)
    if packed.shape != expected_shape:
        raise ValueError(f"Packed history has shape {packed.shape!r}, expected {expected_shape!r}.")
    if layout.is_dense:
        return PanelValue(domain, packed)

    out = np.full(domain.shape, np.nan, dtype=np.float64)
    positions = layout.packed_positions
    if positions is not None:
        flat_out = out.ravel()
        for row, length in enumerate(layout.lengths):
            count = int(length)
            if count:
                flat_out[positions[row, :count]] = packed[row, :count]
    return PanelValue(domain, out)


def _matrix_rolling(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
    mean: bool = False,
    operation: str | None = None,
) -> PanelValue:
    _validate_window(window, min_periods)
    packed = pack_observed_history(source)
    out = _rolling_dense(
        packed,
        window,
        min_periods=min_periods,
        mean=mean,
        operation=operation,
    )
    return panel_value_from_packed_history(source.domain, out)


def _rolling_dense(
    values: np.ndarray,
    window: int,
    *,
    min_periods: int,
    mean: bool,
    operation: str | None,
) -> np.ndarray:
    valid = np.isfinite(values)
    counts = _rolling_cumsum(valid.astype(np.float64), window)
    out = np.full(values.shape, np.nan, dtype=np.float64)
    eligible = counts >= min_periods
    if operation in {"var", "std"}:
        # Compute moments around one per-instrument shift rather than as
        # E[x^2] - E[x]^2. The latter loses significant precision for price
        # and amount series whose mean is large relative to their variation.
        counts, moments, _, _ = _rolling_bounded_statistics(values, valid, window)
        eligible = counts >= min_periods
        out = _rolling_sample_variance(
            moments, counts, eligible, standard_deviation=operation == "std"
        )
        maxima = _rolling_extrema(values, valid, eligible, window, maximum=True)
        minima = _rolling_extrema(values, valid, eligible, window, maximum=False)
        # A bounded local moment formula can retain a tiny positive residual for
        # an exactly constant sparse window. Pandas reports zero there.
        out[(counts > 1.0) & (maxima == minima)] = 0.0
        return out
    if operation in {"max", "min"}:
        return _rolling_extrema(values, valid, eligible, window, maximum=operation == "max")
    if operation in {"argmax", "argmin"}:
        return _rolling_arg_extrema(
            values,
            valid,
            eligible,
            window,
            maximum=operation == "argmax",
        )
    sums = _rolling_cumsum(np.where(valid, values, 0.0), window)
    if mean:
        np.divide(sums, counts, out=out, where=eligible)
    else:
        out[eligible] = sums[eligible]
    return out


def rolling_arg_position_values(
    values: np.ndarray,
    window: int,
    *,
    min_periods: int,
    maximum: bool,
) -> np.ndarray:
    """Return rolling periods-since-extreme without per-window callbacks.

    The block prefix/suffix implementation is O(N*T), independent of the
    rolling window length. Ties select the oldest extreme, matching
    ``numpy.argmax`` / ``numpy.argmin`` over an oldest-to-newest window before
    converting that index to periods since the current row.

    Non-finite candidates are excluded according to the run-wide rolling
    missing policy. They still occupy an observed-row position, so the returned
    periods-since distance can span an excluded candidate.
    """
    _validate_window(window, min_periods)
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"values must be two-dimensional, got shape {matrix.shape!r}.")

    valid = np.isfinite(matrix)
    counts = _rolling_cumsum(valid.astype(np.float64), window)
    return _rolling_arg_extrema(
        matrix,
        valid,
        counts >= min_periods,
        window,
        maximum=maximum,
    )


def _rolling_bounded_statistics(
    values: np.ndarray,
    valid: np.ndarray,
    window: int,
    *,
    include_current_statistics: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return counts, centered moments, and current-centered statistics.

    Each rolling window is the union of a prefix from its current ``window``
    block and a suffix from the preceding block.  Their local moments are
    combined with Chan's formula, which avoids subtracting two squares around
    a row-wide shift that can be far from an early or late window.  The current
    delta is formed around the same local shifts, avoiding a second subtraction
    between the large input value and a separately rounded rolling mean.
    """
    counts = np.empty_like(values, dtype=np.float64)
    moments = np.empty_like(values, dtype=np.float64)
    current_deltas = (
        np.full_like(values, np.nan, dtype=np.float64) if include_current_statistics else None
    )
    current_moments = (
        np.full_like(values, np.nan, dtype=np.float64) if include_current_statistics else None
    )
    previous: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    for start in range(0, values.shape[1], window):
        stop = min(start + window, values.shape[1])
        block = values[:, start:stop]
        block_valid = valid[:, start:stop]
        has_valid = block_valid.any(axis=1)
        first_valid = np.argmax(block_valid, axis=1)
        shift = np.where(has_valid, block[np.arange(block.shape[0]), first_valid], 0.0)[:, None]
        centered = np.where(block_valid, block - shift, 0.0)
        prefix_counts = np.cumsum(block_valid, axis=1, dtype=np.float64)
        prefix_sums = np.cumsum(centered, axis=1, dtype=np.float64)
        prefix_squares = np.cumsum(centered * centered, axis=1, dtype=np.float64)
        current = np.where(block_valid, block, shift) if include_current_statistics else None

        if previous is None:
            counts[:, start:stop] = prefix_counts
            moments[:, start:stop] = _centered_sum_of_squares(
                prefix_sums, prefix_squares, prefix_counts
            )
            if current is not None:
                prefix_offset = shift - current
                relative_sums = prefix_sums + prefix_counts * prefix_offset
                relative_squares = (
                    prefix_squares
                    + 2.0 * prefix_offset * prefix_sums
                    + prefix_counts * prefix_offset * prefix_offset
                )
        else:
            previous_counts, previous_sums, previous_squares, previous_shift = previous
            width = prefix_counts.shape[1]
            suffix_counts = previous_counts[:, [-1]] - previous_counts[:, :width]
            suffix_sums = previous_sums[:, [-1]] - previous_sums[:, :width]
            suffix_squares = previous_squares[:, [-1]] - previous_squares[:, :width]
            counts[:, start:stop] = prefix_counts + suffix_counts
            moments[:, start:stop] = _combine_centered_moments(
                prefix_counts,
                prefix_sums,
                prefix_squares,
                shift,
                suffix_counts,
                suffix_sums,
                suffix_squares,
                previous_shift,
            )
            if current is not None:
                prefix_offset = shift - current
                suffix_offset = previous_shift - current
                relative_sums = (
                    prefix_sums
                    + prefix_counts * prefix_offset
                    + suffix_sums
                    + suffix_counts * suffix_offset
                )
                relative_squares = (
                    prefix_squares
                    + 2.0 * prefix_offset * prefix_sums
                    + prefix_counts * prefix_offset * prefix_offset
                    + suffix_squares
                    + 2.0 * suffix_offset * suffix_sums
                    + suffix_counts * suffix_offset * suffix_offset
                )
        if current_deltas is not None and current_moments is not None:
            block_counts = counts[:, start:stop]
            np.divide(
                -relative_sums,
                block_counts,
                out=current_deltas[:, start:stop],
                where=block_valid & (block_counts > 0.0),
            )
            correction = np.divide(
                relative_sums * relative_sums,
                block_counts,
                out=np.zeros_like(relative_sums),
                where=block_counts > 0.0,
            )
            current_moments[:, start:stop] = np.where(
                block_valid,
                np.maximum(relative_squares - correction, 0.0),
                np.nan,
            )
        previous = (prefix_counts, prefix_sums, prefix_squares, shift)
    return counts, moments, current_deltas, current_moments


def _centered_sum_of_squares(
    sums: np.ndarray,
    squares: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    correction = np.divide(sums * sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return np.maximum(squares - correction, 0.0)


def _combine_centered_moments(
    left_counts: np.ndarray,
    left_sums: np.ndarray,
    left_squares: np.ndarray,
    left_shift: np.ndarray,
    right_counts: np.ndarray,
    right_sums: np.ndarray,
    right_squares: np.ndarray,
    right_shift: np.ndarray,
) -> np.ndarray:
    """Combine two local moment summaries without choosing a global shift."""
    left_moments = _centered_sum_of_squares(left_sums, left_squares, left_counts)
    right_moments = _centered_sum_of_squares(right_sums, right_squares, right_counts)
    total_counts = left_counts + right_counts
    left_mean = left_shift + np.divide(
        left_sums, left_counts, out=np.zeros_like(left_sums), where=left_counts > 0
    )
    right_mean = right_shift + np.divide(
        right_sums, right_counts, out=np.zeros_like(right_sums), where=right_counts > 0
    )
    mean_delta = right_mean - left_mean
    cross = np.divide(
        mean_delta * mean_delta * left_counts * right_counts,
        total_counts,
        out=np.zeros_like(total_counts),
        where=total_counts > 0,
    )
    return np.maximum(left_moments + right_moments + cross, 0.0)


def _rolling_sample_variance(
    moments: np.ndarray,
    counts: np.ndarray,
    eligible: np.ndarray,
    *,
    standard_deviation: bool,
) -> np.ndarray:
    """Return sample moments from bounded local fp64 accumulators."""
    out = np.full(moments.shape, np.nan, dtype=np.float64)
    has_sample = eligible & (counts > 1.0)
    np.divide(moments, counts - 1.0, out=out, where=has_sample)
    return np.sqrt(out) if standard_deviation else out


def _rolling_arg_extrema(
    values: np.ndarray,
    valid: np.ndarray,
    eligible: np.ndarray,
    window: int,
    *,
    maximum: bool,
) -> np.ndarray:
    """Use streaming block reductions for O(N*T) arg-extrema."""
    fill_value = -np.inf if maximum else np.inf
    reducer = np.maximum if maximum else np.minimum
    strictly_better = np.greater if maximum else np.less
    at_least_as_good = np.greater_equal if maximum else np.less_equal
    missing_suffix_index = values.shape[1]
    positions = np.full(values.shape, np.nan, dtype=np.float64)
    previous_suffix_values: np.ndarray | None = None
    previous_suffix_indices: np.ndarray | None = None

    for start in range(0, values.shape[1], window):
        stop = min(start + window, values.shape[1])
        block = values[:, start:stop]
        block_valid = valid[:, start:stop]
        filled_block = np.where(block_valid, block, fill_value)
        prefix_values = reducer.accumulate(filled_block, axis=1)

        new_prefix_best = np.empty(block.shape, dtype=bool)
        new_prefix_best[:, 0] = block_valid[:, 0]
        if block.shape[1] > 1:
            new_prefix_best[:, 1:] = block_valid[:, 1:] & strictly_better(
                filled_block[:, 1:], prefix_values[:, :-1]
            )
        global_positions = np.arange(start, stop, dtype=np.intp)[None, :]
        best_indices = np.maximum.accumulate(
            np.where(new_prefix_best, global_positions, -1),
            axis=1,
        )

        if previous_suffix_values is not None and previous_suffix_indices is not None:
            combined_width = min(block.shape[1], window - 1)
            left_values = previous_suffix_values[:, 1 : combined_width + 1]
            left_indices = previous_suffix_indices[:, 1 : combined_width + 1]
            right_values = prefix_values[:, :combined_width]
            right_indices = best_indices[:, :combined_width]
            prefer_left = (left_indices != missing_suffix_index) & (
                (right_indices < 0) | at_least_as_good(left_values, right_values)
            )
            best_indices[:, :combined_width] = np.where(
                prefer_left,
                left_indices,
                right_indices,
            )

        has_best = best_indices >= 0
        output_mask = eligible[:, start:stop] & has_best
        distances = global_positions - best_indices
        block_positions = positions[:, start:stop]
        block_positions[output_mask] = distances[output_mask]

        if stop < values.shape[1]:
            suffix_values = reducer.accumulate(filled_block[:, ::-1], axis=1)[:, ::-1]
            suffix_matches = block_valid & (filled_block == suffix_values)
            previous_suffix_values = suffix_values
            previous_suffix_indices = np.minimum.accumulate(
                np.where(suffix_matches, global_positions, missing_suffix_index)[:, ::-1],
                axis=1,
            )[:, ::-1]

    return positions


def _rolling_extrema(
    values: np.ndarray,
    valid: np.ndarray,
    eligible: np.ndarray,
    window: int,
    *,
    maximum: bool,
) -> np.ndarray:
    """Use block prefix/suffix reductions for O(N*T) rolling extrema."""
    fill_value = -np.inf if maximum else np.inf
    filled = np.where(valid, values, fill_value)
    prefix = np.empty_like(filled)
    suffix = np.empty_like(filled)
    reducer = np.maximum if maximum else np.minimum
    for start in range(0, values.shape[1], window):
        stop = min(start + window, values.shape[1])
        prefix[:, start:stop] = reducer.accumulate(filled[:, start:stop], axis=1)
        suffix[:, start:stop] = reducer.accumulate(filled[:, start:stop][:, ::-1], axis=1)[:, ::-1]

    out = prefix.copy()
    if window <= values.shape[1]:
        out[:, window - 1 :] = reducer(
            suffix[:, : values.shape[1] - window + 1],
            prefix[:, window - 1 :],
        )
    out[~eligible] = np.nan
    return out


def _rolling_linear_sum(values: np.ndarray, window: int) -> np.ndarray:
    """Return rolling sums with oldest-to-newest positional weights 1..window.

    The recurrence is reset at every window boundary, bounding floating-point
    drift while keeping time and memory linear in the panel size.
    """
    out = np.empty_like(values, dtype=np.float64)
    rolling_sums = _rolling_cumsum(values, window)
    state = np.zeros(values.shape[0], dtype=np.float64)
    for column in range(values.shape[1]):
        width = min(column + 1, window)
        if column % window == 0:
            start = max(0, column - window + 1)
            weights = np.arange(1, column - start + 2, dtype=np.float64)
            state = np.sum(values[:, start : column + 1] * weights[None, :], axis=1)
        elif column < window:
            state = state + float(width) * values[:, column]
        else:
            state = state + float(window) * values[:, column] - rolling_sums[:, column - 1]
        out[:, column] = state
    return out


def _rolling_cumsum(values: np.ndarray, window: int) -> np.ndarray:
    """Return rolling sums with prefix accumulators bounded to one window.

    A conventional global prefix sum eventually reaches a scale where
    subtracting its adjacent entries cannot retain a small rolling residual.
    Partitioning at ``window`` boundaries means every output combines a prefix
    from the current block and a suffix from the preceding one, so no
    accumulator contains more than ``window`` inputs.
    """
    out = np.empty_like(values, dtype=np.float64)
    previous_prefix: np.ndarray | None = None
    for start in range(0, values.shape[1], window):
        stop = min(start + window, values.shape[1])
        prefix = np.cumsum(values[:, start:stop], axis=1, dtype=np.float64)
        if previous_prefix is None:
            out[:, start:stop] = prefix
        else:
            out[:, start:stop] = (
                prefix + previous_prefix[:, [-1]] - previous_prefix[:, : prefix.shape[1]]
            )
        previous_prefix = prefix
    return out


def matrix_rolling_skew(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Bias-corrected sample skewness (pandas / Qlib ``Skew``) over observed history."""
    return _matrix_standardized_moment(source, window, min_periods, order=3, biased=False)


def matrix_rolling_kurt(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Unbiased Fisher excess kurtosis (pandas / Qlib ``Kurt``) over observed history."""
    return _matrix_standardized_moment(source, window, min_periods, order=4, biased=False)


def matrix_rolling_skew_biased(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Population skewness ``m3 / m2**1.5`` over observed history."""
    return _matrix_standardized_moment(source, window, min_periods, order=3, biased=True)


def matrix_rolling_kurt_biased(
    source: PanelValue,
    window: int,
    *,
    min_periods: int,
) -> PanelValue:
    """Population excess kurtosis ``m4 / m2**2 - 3`` over observed history."""
    return _matrix_standardized_moment(source, window, min_periods, order=4, biased=True)


def _matrix_standardized_moment(
    source: PanelValue,
    window: int,
    min_periods: int,
    *,
    order: int,
    biased: bool,
) -> PanelValue:
    packed = pack_observed_history(source)
    out = rolling_standardized_moment_values(
        packed, window, min_periods=min_periods, order=order, biased=biased
    )
    return panel_value_from_packed_history(source.domain, out)


def rolling_standardized_moment_values(
    values: np.ndarray,
    window: int,
    *,
    min_periods: int,
    order: int,
    biased: bool,
) -> np.ndarray:
    """Rolling skewness (``order=3``) or excess kurtosis (``order=4``).

    Non-finite values are dropped as window members.  A window needs at least
    ``max(min_periods, order)`` members.  Each window's central moments come
    from its own members only (``_rolling_central_moments``), so neither a
    large baseline nor a value that has left the window can leak into them.

    Degenerate windows, whose biased variance is at or below the rounding
    resolution of their mean (``m2 <= (eps * mean) ** 2``), have no defined
    shape and give NaN.  An exactly constant window is the one exception for
    the bias-corrected forms: it gives ``0`` skewness and ``-3`` kurtosis, as
    pandas and Qlib do, so a delegated and a local node agree there.
    """
    if order not in (3, 4):
        raise ValueError(f"order must be 3 or 4, got {order!r}.")
    _validate_window(window, min_periods)
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"values must be two-dimensional, got shape {matrix.shape!r}.")
    out = np.full(matrix.shape, np.nan, dtype=np.float64)
    # The kernel holds about fifteen row-chunk-sized temporaries; chunking the
    # instruments bounds that, and rows are independent.
    for start in range(0, matrix.shape[0], _MOMENT_ROW_CHUNK):
        rows = slice(start, start + _MOMENT_ROW_CHUNK)
        out[rows] = _standardized_moment_rows(
            matrix[rows], window, min_periods=min_periods, order=order, biased=biased
        )
    return out


_MOMENT_ROW_CHUNK = 256


def _standardized_moment_rows(
    matrix: np.ndarray,
    window: int,
    *,
    min_periods: int,
    order: int,
    biased: bool,
) -> np.ndarray:
    valid = np.isfinite(matrix)
    counts, means, m2, m3, m4 = _rolling_central_moments(matrix, valid, window)
    eligible = counts >= max(min_periods, order)
    out = np.full(matrix.shape, np.nan, dtype=np.float64)
    if not eligible.any():
        return out
    n = np.where(eligible, counts, 1.0)
    variance = m2 / n
    resolution = np.finfo(np.float64).eps * means
    shaped = eligible & (variance > resolution * resolution)
    with np.errstate(all="ignore"):
        if order == 3:
            ratio = (m3 / n) / variance**1.5
            if biased:
                result = ratio
            else:
                result = np.sqrt(n * (n - 1.0)) / (n - 2.0) * ratio
        else:
            ratio = (m4 / n) / (variance * variance)
            if biased:
                result = ratio - 3.0
            else:
                result = ((n * n - 1.0) * ratio - 3.0 * (n - 1.0) ** 2) / ((n - 2.0) * (n - 3.0))
    out[shaped] = result[shaped]
    if not biased:
        maxima = _rolling_extrema(matrix, valid, eligible, window, maximum=True)
        minima = _rolling_extrema(matrix, valid, eligible, window, maximum=False)
        out[eligible & (maxima == minima)] = 0.0 if order == 3 else -3.0
    return out


def _rolling_central_moments(
    values: np.ndarray,
    valid: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Count, mean and central sums ``M2..M4`` of every rolling window.

    The history is cut into blocks of ``window`` rows.  A window ending at
    position ``j`` of block ``b`` is the prefix ``0..j`` of block ``b`` joined
    with the suffix ``j+1..`` of block ``b - 1``; both lie entirely inside the
    window, so no accumulator ever holds a row outside its window.

    Each half is accumulated with the one-pass central updates (Welford /
    Pebay) on deviations from a shift that is a member of every window using
    that half: a prefix is shifted by its block's first valid value and a
    suffix by its block's last valid value.  Deviations are therefore bounded
    by the window's own range, whatever the baseline.  The halves are merged
    with Pebay's pairwise formulas, taking the difference of the two shifts
    separately from the difference of the small local means.  The loops run
    over the ``window`` positions of a block, vectorized across instruments
    and blocks.
    """
    rows, length = values.shape
    blocks = max(1, -(-length // window))
    padded = blocks * window
    x = np.zeros((rows, padded), dtype=np.float64)
    v = np.zeros((rows, padded), dtype=bool)
    x[:, :length] = np.where(valid, values, 0.0)
    v[:, :length] = valid
    x = x.reshape(rows, blocks, window)
    v = v.reshape(rows, blocks, window)

    has_valid = v.any(axis=2)
    first = np.take_along_axis(x, np.argmax(v, axis=2)[:, :, None], axis=2)[:, :, 0]
    last_index = window - 1 - np.argmax(v[:, :, ::-1], axis=2)
    last = np.take_along_axis(x, last_index[:, :, None], axis=2)[:, :, 0]
    first_shift = np.where(has_valid, first, 0.0)
    last_shift = np.where(has_valid, last, 0.0)

    prefix = _accumulate_central_moments(
        np.where(v, x - first_shift[:, :, None], 0.0), v, range(window)
    )
    # suffix[..., j] summarizes positions j..window-1; position ``window`` is empty.
    suffix = _accumulate_central_moments(
        np.where(v, x - last_shift[:, :, None], 0.0), v, range(window - 1, -1, -1)
    )
    suffix = tuple(np.concatenate([part, np.zeros((rows, blocks, 1))], axis=2) for part in suffix)
    # The window ending at position j of block b takes block b - 1 from j + 1 on.
    previous = tuple(
        np.concatenate([np.zeros((rows, 1, window)), part[:, :-1, 1:]], axis=1) for part in suffix
    )
    previous_shift = np.concatenate([np.zeros((rows, 1)), last_shift[:, :-1]], axis=1)
    merged = _merge_central_moments(
        prefix,
        np.broadcast_to(first_shift[:, :, None], x.shape),
        previous,
        np.broadcast_to(previous_shift[:, :, None], x.shape),
    )
    return tuple(part.reshape(rows, padded)[:, :length] for part in merged)


def _accumulate_central_moments(
    x: np.ndarray,
    v: np.ndarray,
    positions: range,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Running ``(n, mean, M2, M3, M4)`` over ``positions`` of every block."""
    shape = x.shape[:2]
    n = np.zeros(shape)
    mean = np.zeros(shape)
    m2 = np.zeros(shape)
    m3 = np.zeros(shape)
    m4 = np.zeros(shape)
    outputs = tuple(np.empty(x.shape) for _ in range(5))
    for position in positions:
        member = v[:, :, position]
        grown = n + member
        delta = np.where(member, x[:, :, position] - mean, 0.0)
        step = np.divide(delta, grown, out=np.zeros(shape), where=member)
        step2 = step * step
        term = delta * step * n
        m4 = m4 + term * step2 * (grown * grown - 3.0 * grown + 3.0) + 6.0 * step2 * m2
        m4 = m4 - 4.0 * step * m3
        m3 = m3 + term * step * (grown - 2.0) - 3.0 * step * m2
        m2 = m2 + term
        mean = mean + step
        n = grown
        for output, state in zip(outputs, (n, mean, m2, m3, m4), strict=True):
            output[:, :, position] = state
    return outputs


def _merge_central_moments(
    left: tuple[np.ndarray, ...],
    left_shift: np.ndarray,
    right: tuple[np.ndarray, ...],
    right_shift: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pebay's pairwise combination of two disjoint, separately shifted summaries.

    Each summary's mean is relative to its own shift.  The returned mean is
    absolute; it only sets the degenerate-variance threshold.
    """
    na, ma, m2a, m3a, m4a = left
    nb, mb, m2b, m3b, m4b = right
    n = na + nb
    both = (na > 0.0) & (nb > 0.0)
    safe = np.where(n > 0.0, n, 1.0)
    # An empty side has zero sums; the difference of means then plays no part.
    delta = np.where(both, (right_shift - left_shift) + (mb - ma), 0.0)
    mean = np.where(
        na > 0.0,
        left_shift + ma + delta * nb / safe,
        np.where(nb > 0.0, right_shift + mb, 0.0),
    )
    nab = na * nb
    m2 = m2a + m2b + delta * delta * nab / safe
    m3 = (
        m3a
        + m3b
        + delta**3 * nab * (na - nb) / (safe * safe)
        + 3.0 * delta * (na * m2b - nb * m2a) / safe
    )
    m4 = (
        m4a
        + m4b
        + delta**4 * nab * (na * na - nab + nb * nb) / safe**3
        + 6.0 * delta * delta * (na * na * m2b + nb * nb * m2a) / (safe * safe)
        + 4.0 * delta * (na * m3b - nb * m3a) / safe
    )
    return n, mean, m2, m3, m4


def _validate_window(window: int, min_periods: int) -> None:
    if window <= 0:
        raise ValueError(f"window must be positive, got {window!r}.")
    if min_periods <= 0 or min_periods > window:
        raise ValueError(f"min_periods must be in [1, window], got {min_periods!r}.")


__all__ = [
    "matrix_cross_sectional_group_demean",
    "matrix_cross_sectional_kurtosis",
    "matrix_cross_sectional_median",
    "matrix_cross_sectional_quantile",
    "matrix_cross_sectional_scale",
    "matrix_ewm_adjusted",
    "matrix_linear_decay",
    "matrix_pair_regression",
    "matrix_smoothed_moving_average",
    "matrix_cross_sectional_rank",
    "pack_observed_history",
    "panel_value_from_packed_history",
    "rolling_median_mad_values",
    "rolling_standardized_moment_values",
    "matrix_cross_sectional_zscore",
    "matrix_delay",
    "matrix_wilder_rma",
    "matrix_rolling_mean",
    "matrix_rolling_max",
    "matrix_rolling_min",
    "matrix_rolling_product",
    "matrix_rolling_sum",
    "matrix_rolling_std",
    "matrix_rolling_var",
    "matrix_rolling_zscore",
    "matrix_rolling_skew",
    "matrix_rolling_skew_biased",
    "matrix_rolling_kurt",
    "matrix_rolling_kurt_biased",
    "matrix_sequence_regression",
]
