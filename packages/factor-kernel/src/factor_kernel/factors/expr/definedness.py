"""Node definedness and the run's universe membership (SPEC-0005).

A key of an expression node can be undefined even though the provider
observed it, for example a cross-sectional node on a day the instrument was not
in the run's universe.  Such a key holds NaN, but unlike an observed missing
value no missing-value policy may turn it into a value: a comparison on it is
not ``false`` and a rolling window does not count it as a member.

This module owns three things:

- ``UniverseMembership``: which instrument belongs to the run's universe on
  which date, a run-level input shared by every node;
- the definedness rule of each executable primitive, derived from the
  primitive's existing handler, window and missing semantics rather than from
  a parallel per-operator table;
- the mask arithmetic on an instrument's own observation rows (the rolling
  clock) and the interning that lets nodes share equal masks.

The production Qlib provider sets the membership from the market's spans
(SPEC-0005 2.0.0).  ``universe_membership_scope`` sets one for an injected
evaluator, which has none otherwise; it is not exported through
``factor_kernel.api``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from ..panel import PanelDomain
from ..specs import RecursiveMissingSemantics, RollingDropMissingSemantics

DefinednessRule = Literal[
    "passthrough",
    "elementwise",
    "select",
    "cross_sectional",
    "lag",
    "lag_and_current",
    "window_any",
    "current",
    "cumulative_any",
]

_PASSTHROUGH_HANDLERS = frozenset({"group", "literal", "external_field"})
_ELEMENTWISE_HANDLERS = frozenset(
    {
        "binary",
        "comparison",
        "logical",
        "unary",
        "elementwise_unary",
        "elementwise_binary",
    }
)
_CROSS_SECTIONAL_HANDLERS = frozenset(
    {
        "cross_sectional",
        "cross_sectional_quantile",
        "cross_sectional_scale",
        "industry_neutralize",
    }
)
# ``DELAY`` reads only the lagged row; ``DELTA`` and the percentage changes
# read both the current and the lagged row.
_LAG_HANDLERS: dict[str, DefinednessRule] = {
    "delay": "lag",
    "delta": "lag_and_current",
    "pandas_pct_change": "lag_and_current",
}


class DefinednessRuleError(RuntimeError):
    """An executable primitive whose definedness rule cannot be resolved."""


def definedness_rule(handler_key: str, missing_semantics: object) -> DefinednessRule:
    """Resolve the one definedness rule of an executable primitive.

    Elementwise, select (``IF``) and cross-sectional handlers are identified by
    their handler.
    Every other local handler is a time-series primitive, and its rule follows
    from the missing semantics the plan already resolved for it:

    - rolling ``emit_reduction``: defined when the window holds a defined input;
    - rolling ``require_current``: defined when the current input is defined;
    - recursive ``output=mask``: defined when the current input is defined;
    - recursive ``output=emit_state``: defined once any input has been defined.
    """
    if handler_key in _PASSTHROUGH_HANDLERS:
        return "passthrough"
    if handler_key in _ELEMENTWISE_HANDLERS:
        return "elementwise"
    if handler_key == "ternary":
        # ``IF`` reads one branch per key: only the branch the condition
        # selects must be defined there.
        return "select"
    if handler_key in _CROSS_SECTIONAL_HANDLERS:
        return "cross_sectional"
    lag_rule = _LAG_HANDLERS.get(handler_key)
    if lag_rule is not None:
        return lag_rule
    if isinstance(missing_semantics, RollingDropMissingSemantics):
        if missing_semantics.output == "emit_reduction":
            return "window_any"
        if missing_semantics.output == "require_current":
            return "current"
    if isinstance(missing_semantics, RecursiveMissingSemantics):
        if missing_semantics.output == "mask":
            return "current"
        if missing_semantics.output == "emit_state":
            return "cumulative_any"
    raise DefinednessRuleError(
        f"Handler {handler_key!r} with missing semantics {missing_semantics!r} "
        "has no definedness rule."
    )


@dataclass(frozen=True, eq=False)
class UniverseMembership:
    """Which instrument belongs to the run's universe on which date.

    ``mask[i, t]`` is true when ``instruments[i]`` is a member on ``dates[t]``.
    A key the membership does not cover is not a member, so the membership must
    span the provider history the run reads, not only the output range.
    """

    dates: pd.DatetimeIndex
    instruments: pd.Index
    mask: np.ndarray
    fingerprint: str = field(init=False, compare=False)
    _on_domain: dict[int, tuple[PanelDomain, np.ndarray]] = field(
        init=False, default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        dates = pd.DatetimeIndex(pd.to_datetime(self.dates), name="datetime")
        instruments = pd.Index(
            [str(instrument).strip() for instrument in self.instruments],
            name="instrument",
        )
        if dates.has_duplicates or instruments.has_duplicates:
            raise ValueError("UniverseMembership dates and instruments must be unique.")
        mask = np.asarray(self.mask, dtype=bool)
        if mask.shape != (len(instruments), len(dates)):
            raise ValueError(
                f"UniverseMembership mask has shape {mask.shape}, "
                f"expected {(len(instruments), len(dates))}."
            )
        mask = mask.copy()
        mask.setflags(write=False)
        digest = hashlib.sha256()
        digest.update(np.asarray(dates.asi8, dtype="<i8").tobytes())
        for instrument in instruments:
            encoded = str(instrument).encode("utf-8")
            digest.update(len(encoded).to_bytes(4, "little"))
            digest.update(encoded)
        digest.update(np.packbits(mask, bitorder="little").tobytes())
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "instruments", instruments)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "fingerprint", digest.hexdigest())

    @classmethod
    def from_long(
        cls,
        frame: pd.DataFrame,
        *,
        date_col: str = "datetime",
        instrument_col: str = "instrument",
    ) -> UniverseMembership:
        """Build membership from the ``(datetime, instrument)`` member keys."""
        dates = pd.DatetimeIndex(sorted(pd.to_datetime(frame[date_col]).unique()))
        instruments = pd.Index(sorted(frame[instrument_col].astype(str).str.strip().unique()))
        mask = np.zeros((len(instruments), len(dates)), dtype=bool)
        rows = instruments.get_indexer(frame[instrument_col].astype(str).str.strip())
        columns = dates.get_indexer(pd.DatetimeIndex(pd.to_datetime(frame[date_col])))
        mask[rows, columns] = True
        return cls(dates, instruments, mask)

    @classmethod
    def from_spans(
        cls,
        calendar: pd.DatetimeIndex,
        spans: dict[str, tuple[tuple[pd.Timestamp, pd.Timestamp], ...]],
    ) -> UniverseMembership:
        """Build membership from inclusive, day-granular ``(start, end)`` spans.

        Qlib's index spans name trading dates, stored as midnight.  A span
        covers every calendar position on its dates, so on an intraday calendar
        the end date includes all of that day's bars, not only a bar at
        midnight.  Adjacent spans need no merging: membership is read per
        calendar position.
        """
        dates = pd.DatetimeIndex(calendar)
        if not dates.is_monotonic_increasing:
            raise ValueError("UniverseMembership.from_spans needs a sorted calendar.")
        instruments = pd.Index(sorted(spans))
        mask = np.zeros((len(instruments), len(dates)), dtype=bool)
        one_day = pd.Timedelta(days=1)
        for row, instrument in enumerate(instruments):
            for start, end in spans[instrument]:
                first = dates.searchsorted(pd.Timestamp(start).normalize(), side="left")
                stop = dates.searchsorted(pd.Timestamp(end).normalize() + one_day, side="left")
                mask[row, first:stop] = True
        return cls(dates, instruments, mask)

    def on_domain(self, domain: PanelDomain) -> np.ndarray:
        """Membership read at every key of ``domain``; uncovered keys are false."""
        cached = self._on_domain.get(id(domain))
        if cached is not None and cached[0] is domain:
            return cached[1]
        out = np.zeros(domain.shape, dtype=bool)
        rows = self.instruments.get_indexer(domain.instruments)
        columns = self.dates.get_indexer(domain.dates)
        keep_rows = np.flatnonzero(rows >= 0)
        keep_columns = np.flatnonzero(columns >= 0)
        if keep_rows.size and keep_columns.size:
            out[np.ix_(keep_rows, keep_columns)] = self.mask[
                np.ix_(rows[keep_rows], columns[keep_columns])
            ]
        out &= domain.observation_mask
        out.setflags(write=False)
        self._on_domain[id(domain)] = (domain, out)
        return out


_ACTIVE_UNIVERSE_MEMBERSHIP: ContextVar[UniverseMembership | None] = ContextVar(
    "factor_kernel_universe_membership",
    default=None,
)


def active_universe_membership() -> UniverseMembership | None:
    """The membership evaluations in the current context apply, if any."""
    return _ACTIVE_UNIVERSE_MEMBERSHIP.get()


@contextmanager
def universe_membership_scope(membership: UniverseMembership | None) -> Iterator[None]:
    """Internal entry: evaluate everything inside the block with ``membership``.

    Cross-sectional nodes then rank, scale or neutralize only the day's
    members, and every root emits only member keys.  Results computed under a
    membership never read or write the on-disk expression cache, whose key
    does not include it.
    """
    token = _ACTIVE_UNIVERSE_MEMBERSHIP.set(membership)
    try:
        yield
    finally:
        _ACTIVE_UNIVERSE_MEMBERSHIP.reset(token)


class DefinednessMaskInterner:
    """Share equal definedness masks across the nodes of one evaluation."""

    def __init__(self) -> None:
        self._masks: dict[tuple[tuple[int, int], str], list[np.ndarray]] = {}
        self.resident_bytes = 0
        self.mask_count = 0

    def intern(self, mask: np.ndarray) -> np.ndarray:
        digest = hashlib.sha1(np.packbits(mask, bitorder="little").tobytes()).hexdigest()
        candidates = self._masks.setdefault((mask.shape, digest), [])
        for candidate in candidates:
            if np.array_equal(candidate, mask):
                return candidate
        shared = mask if not mask.flags.writeable else mask.copy()
        shared.setflags(write=False)
        candidates.append(shared)
        self.resident_bytes += int(shared.nbytes)
        self.mask_count += 1
        return shared


def window_any(member: np.ndarray, domain: PanelDomain, window: int) -> np.ndarray:
    """True where the last ``window`` observation rows hold a member row."""
    packed = _pack(member, domain)
    counts = np.cumsum(packed, axis=1, dtype=np.int64)
    lagged = np.zeros_like(counts)
    if window < counts.shape[1]:
        lagged[:, window:] = counts[:, :-window]
    return _unpack(counts - lagged > 0, domain)


def lagged(member: np.ndarray, domain: PanelDomain, periods: int) -> np.ndarray:
    """Definedness of the row ``periods`` observation rows back.

    A row whose lagged position precedes the instrument's first observed row
    has nothing to reference; it counts as a defined missing value when the
    current row is defined, the way a provider row with NaN does, so the
    history boundary of a raw field stays what it was.
    """
    packed = _pack(member, domain)
    out = packed.copy()
    if periods < packed.shape[1]:
        out[:, periods:] = packed[:, :-periods]
    return _unpack(out, domain)


def cumulative_any(member: np.ndarray, domain: PanelDomain) -> np.ndarray:
    """True from the first member row of each instrument onwards."""
    return _unpack(np.logical_or.accumulate(_pack(member, domain), axis=1), domain)


def _pack(mask: np.ndarray, domain: PanelDomain) -> np.ndarray:
    layout = domain.observed_history_layout
    if layout.is_dense:
        return np.asarray(mask, dtype=bool)
    positions = layout.packed_positions
    packed_mask = layout.packed_mask
    assert positions is not None and packed_mask is not None
    packed = np.zeros(positions.shape, dtype=bool)
    packed[packed_mask] = mask.ravel()[positions[packed_mask]]
    return packed


def _unpack(packed: np.ndarray, domain: PanelDomain) -> np.ndarray:
    layout = domain.observed_history_layout
    if layout.is_dense:
        return np.asarray(packed, dtype=bool)
    positions = layout.packed_positions
    packed_mask = layout.packed_mask
    assert positions is not None and packed_mask is not None
    out = np.zeros(domain.shape[0] * domain.shape[1], dtype=bool)
    out[positions[packed_mask]] = packed[packed_mask]
    return out.reshape(domain.shape)


__all__ = [
    "DefinednessMaskInterner",
    "DefinednessRule",
    "DefinednessRuleError",
    "UniverseMembership",
    "active_universe_membership",
    "cumulative_any",
    "definedness_rule",
    "lagged",
    "universe_membership_scope",
    "window_any",
]
