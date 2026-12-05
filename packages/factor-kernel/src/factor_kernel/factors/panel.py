"""Fixed-shape factor evaluation panel utilities.

The native factor engine uses an explicit ``N instruments x T dates`` panel
instead of letting each operator deal with long dataframes.  Missing entries
stay as ``NaN``; masks carry universe and tradability semantics.

Three different facts about a key are kept apart (SPEC-0005):

- the provider observed it (``PanelDomain.observation_mask``, the rolling
  clock; an observed key may still hold NaN, such as a suspended day);
- the instrument belonged to the run's universe that day (a run-level
  ``UniverseMembership``, applied by cross-sectional nodes and the root);
- the expression node is defined there (``PanelValue.defined_mask``).  An
  undefined key holds NaN like a missing value, but no missing-value policy
  turns it into a value: a condition on it is not ``false``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True, eq=False)
class ObservedHistoryLayout:
    """Immutable packed-row index shared by rolling kernels on one domain.

    ``packed_positions`` maps each non-padding packed slot to the C-order flat
    offset in the full panel. ``packed_mask`` identifies those slots; both are
    ``None`` for a dense domain.
    """

    lengths: np.ndarray
    packed_positions: np.ndarray | None
    packed_mask: np.ndarray | None
    max_length: int

    @classmethod
    def from_observation_mask(cls, observation_mask: np.ndarray) -> ObservedHistoryLayout:
        lengths = np.count_nonzero(observation_mask, axis=1).astype(np.intp, copy=False)
        lengths = _readonly(lengths)
        if observation_mask.all():
            return cls(
                lengths=lengths,
                packed_positions=None,
                packed_mask=None,
                max_length=observation_mask.shape[1],
            )

        max_length = int(lengths.max(initial=0))
        packed_positions = np.full(
            (observation_mask.shape[0], max_length),
            -1,
            dtype=np.intp,
        )
        history_width = observation_mask.shape[1]
        for row, mask in enumerate(observation_mask):
            positions = np.flatnonzero(mask)
            packed_positions[row, : positions.size] = row * history_width + positions
        return cls(
            lengths=lengths,
            packed_positions=_readonly(packed_positions),
            packed_mask=_readonly(packed_positions >= 0),
            max_length=max_length,
        )

    @property
    def is_dense(self) -> bool:
        return self.packed_positions is None


@dataclass(frozen=True, eq=False)
class PanelDomain:
    """Immutable keyed domain shared by expression values.

    The observation mask is factual provider state: ``False`` means that the
    key did not exist, while ``True`` with a NaN value is an observed missing
    value.  Cached position maps let every backend reuse that distinction
    without rebuilding pandas indexes at each expression node.
    """

    dates: pd.DatetimeIndex
    instruments: pd.Index
    observation_mask: np.ndarray
    observed_positions: tuple[np.ndarray, ...] = field(init=False, repr=False, compare=False)
    observed_history_layout: ObservedHistoryLayout = field(init=False, repr=False, compare=False)
    long_rows: np.ndarray = field(init=False, repr=False, compare=False)
    long_columns: np.ndarray = field(init=False, repr=False, compare=False)
    fingerprint: str = field(init=False, compare=False)

    def __post_init__(self) -> None:
        dates = pd.DatetimeIndex(pd.to_datetime(self.dates), name="datetime")
        instruments = pd.Index(
            [str(instrument).strip() for instrument in self.instruments],
            name="instrument",
        )
        if dates.hasnans:
            raise ValueError("PanelDomain dates must not contain NaT.")
        if dates.has_duplicates:
            raise ValueError("PanelDomain dates must be unique.")
        if instruments.has_duplicates:
            raise ValueError("PanelDomain instruments must be unique after normalization.")
        if any(not instrument for instrument in instruments):
            raise ValueError("PanelDomain instruments must not be empty after normalization.")

        observation_mask = _as_bool_matrix(
            self.observation_mask,
            name="observation_mask",
            expected_shape=(len(instruments), len(dates)),
        ).copy()
        observation_mask.setflags(write=False)

        rows, columns = np.nonzero(observation_mask)
        if rows.size:
            instrument_labels = instruments.to_numpy(dtype=str)[rows]
            order = np.lexsort((instrument_labels, dates.asi8[columns]))
            long_rows = rows[order]
            long_columns = columns[order]
        else:
            long_rows = rows
            long_columns = columns
        long_rows.setflags(write=False)
        long_columns.setflags(write=False)

        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "instruments", instruments)
        object.__setattr__(self, "observation_mask", observation_mask)
        object.__setattr__(
            self,
            "observed_positions",
            tuple(_readonly(np.flatnonzero(row)) for row in observation_mask),
        )
        object.__setattr__(
            self,
            "observed_history_layout",
            ObservedHistoryLayout.from_observation_mask(observation_mask),
        )
        object.__setattr__(self, "long_rows", long_rows)
        object.__setattr__(self, "long_columns", long_columns)
        object.__setattr__(
            self,
            "fingerprint",
            _panel_domain_fingerprint(dates, instruments, observation_mask),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.instruments), len(self.dates))


@dataclass(frozen=True, eq=False)
class PanelValue:
    """One immutable fp64 expression value on a factual keyed domain.

    ``defined_mask`` marks the keys on which this node is defined.  ``None``
    means every observed key, the common case, which is stored without a
    matrix of its own.  An explicit mask must lie inside the observation mask,
    and every observed key outside it must hold NaN.
    """

    domain: PanelDomain
    values: np.ndarray
    defined_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        values = _as_float_matrix(
            self.values,
            name="values",
            expected_shape=self.domain.shape,
        )
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        if self.defined_mask is None:
            return
        defined = _as_bool_matrix(
            self.defined_mask,
            name="defined_mask",
            expected_shape=self.domain.shape,
        )
        observation_mask = self.domain.observation_mask
        if np.any(defined & ~observation_mask):
            raise ValueError("defined_mask must lie inside the domain's observation mask.")
        undefined_observed = observation_mask & ~defined
        if not undefined_observed.any():
            object.__setattr__(self, "defined_mask", None)
            return
        if not np.isnan(values[undefined_observed]).all():
            raise ValueError("Every observed key outside defined_mask must hold NaN.")
        if defined.flags.writeable:
            defined = defined.copy()
            defined.setflags(write=False)
        object.__setattr__(self, "defined_mask", defined)

    @property
    def observation_mask(self) -> np.ndarray:
        return self.domain.observation_mask

    @property
    def defined(self) -> np.ndarray:
        """Keys on which this node is defined: ``defined_mask`` or every observed key."""
        return self.observation_mask if self.defined_mask is None else self.defined_mask

    @property
    def observed_positions(self) -> tuple[np.ndarray, ...]:
        return self.domain.observed_positions

    def to_long(self, *, value_name: str = "factor_value") -> pd.DataFrame:
        rows = self.domain.long_rows
        columns = self.domain.long_columns
        out = pd.DataFrame(
            {
                "instrument": self.domain.instruments.to_numpy(dtype=str)[rows],
                "datetime": self.domain.dates.to_numpy()[columns],
                value_name: self.values[rows, columns],
            }
        )
        return out


class PanelDomainInterner:
    """Reuse equal immutable domains within one evaluation batch."""

    def __init__(self) -> None:
        self._domains: dict[str, list[PanelDomain]] = {}

    def intern(self, domain: PanelDomain) -> PanelDomain:
        candidates = self._domains.setdefault(domain.fingerprint, [])
        for candidate in candidates:
            if _same_panel_domain(candidate, domain):
                return candidate
        candidates.append(domain)
        return domain

    def __len__(self) -> int:
        return sum(len(domains) for domains in self._domains.values())


@dataclass(frozen=True, eq=False)
class AlignedPanelValues:
    """Two values aligned to one output domain without losing side presence."""

    domain: PanelDomain
    left_values: np.ndarray
    right_values: np.ndarray
    left_observation_mask: np.ndarray
    right_observation_mask: np.ndarray
    left_defined_mask: np.ndarray
    right_defined_mask: np.ndarray

    def __post_init__(self) -> None:
        for name in ("left_values", "right_values"):
            values = _as_float_matrix(
                getattr(self, name), name=name, expected_shape=self.domain.shape
            )
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        for name in (
            "left_observation_mask",
            "right_observation_mask",
            "left_defined_mask",
            "right_defined_mask",
        ):
            mask = _as_bool_matrix(getattr(self, name), name=name, expected_shape=self.domain.shape)
            mask.setflags(write=False)
            object.__setattr__(self, name, mask)


@dataclass(frozen=True)
class FixedPanel:
    """A fixed ``instrument x date`` panel for fields and masks."""

    fields: dict[str, np.ndarray]
    dates: pd.DatetimeIndex
    instruments: pd.Index
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    _observation_domain: PanelDomain | None = field(
        init=False, default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        dates = pd.DatetimeIndex(pd.to_datetime(self.dates), name="datetime")
        instruments = pd.Index(
            [str(instrument).strip() for instrument in self.instruments],
            name="instrument",
        )
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "instruments", instruments)

        expected_shape = (len(instruments), len(dates))
        normalized_fields = {
            str(name): _as_float_matrix(value, name=str(name), expected_shape=expected_shape)
            for name, value in self.fields.items()
        }
        if not normalized_fields:
            raise ValueError("FixedPanel requires at least one field.")
        normalized_masks = {
            str(name): _as_bool_matrix(value, name=str(name), expected_shape=expected_shape)
            for name, value in self.masks.items()
        }
        observation_domain = None
        if "observation_mask" in normalized_masks:
            observation_domain = PanelDomain(
                dates,
                instruments,
                normalized_masks["observation_mask"],
            )
            normalized_masks["observation_mask"] = observation_domain.observation_mask
        object.__setattr__(self, "fields", normalized_fields)
        object.__setattr__(self, "masks", normalized_masks)
        object.__setattr__(self, "_observation_domain", observation_domain)

    @property
    def shape(self) -> tuple[int, int]:
        """Return ``(num_instruments, num_dates)``."""
        return (len(self.instruments), len(self.dates))

    @property
    def num_instruments(self) -> int:
        return len(self.instruments)

    @property
    def num_dates(self) -> int:
        return len(self.dates)

    def field(self, name: str) -> np.ndarray:
        """Return one field matrix by name."""
        key = str(name)
        if key not in self.fields:
            raise KeyError(f"FixedPanel field not found: {key!r}")
        return self.fields[key]

    def mask(self, name: str) -> np.ndarray:
        """Return one mask matrix by name."""
        key = str(name)
        if key not in self.masks:
            raise KeyError(f"FixedPanel mask not found: {key!r}")
        return self.masks[key]

    @property
    def observation_domain(self) -> PanelDomain:
        """Return the shared keyed domain for observed expression values."""
        if self._observation_domain is None:
            raise ValueError("FixedPanel has no observation_mask keyed domain.")
        return self._observation_domain

    def replace(
        self,
        *,
        fields: dict[str, np.ndarray] | None = None,
        masks: dict[str, np.ndarray] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FixedPanel:
        """Return a copy with selected dictionaries replaced or extended."""
        next_fields = dict(self.fields)
        if fields:
            next_fields.update(fields)
        next_masks = dict(self.masks)
        if masks:
            next_masks.update(masks)
        next_metadata = dict(self.metadata)
        if metadata:
            next_metadata.update(metadata)
        return FixedPanel(
            fields=next_fields,
            dates=self.dates,
            instruments=self.instruments,
            masks=next_masks,
            metadata=next_metadata,
        )


@dataclass(frozen=True)
class ObservedPanelValue:
    """Compatibility adapter from ``FixedPanel`` to the shared value contract.

    ``FixedPanel`` owns the date/instrument axes, raw fields, and factual
    masks.  This value wrapper owns the result of one expression subtree.  It
    deliberately requires ``observation_mask`` to be present on the panel:
    a false cell means the provider supplied no key at all, while a true cell
    whose value is ``NaN`` is a real observation with a missing value.  Those
    cases must never be collapsed by a matrix materializer.
    """

    panel: FixedPanel
    values: np.ndarray
    _panel_value: PanelValue = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        panel_value = PanelValue(self.panel.observation_domain, self.values)
        object.__setattr__(self, "values", panel_value.values)
        object.__setattr__(self, "_panel_value", panel_value)

    @property
    def domain(self) -> PanelDomain:
        return self._panel_value.domain

    @property
    def observation_mask(self) -> np.ndarray:
        """Return the provider-key domain for this computed value."""
        return self.domain.observation_mask

    @property
    def observed_positions(self) -> tuple[np.ndarray, ...]:
        return self.domain.observed_positions

    def as_panel_value(self) -> PanelValue:
        return self._panel_value

    def to_long(self, *, value_name: str = "factor_value") -> pd.DataFrame:
        """Return only keys observed in the source provider panel."""
        return self._panel_value.to_long(value_name=value_name)


def panel_values_from_long(
    df: pd.DataFrame,
    *,
    value_columns: list[str],
    date_col: str = "datetime",
    instrument_col: str = "instrument",
    dates: pd.DatetimeIndex | None = None,
    instruments: pd.Index | None = None,
    interner: PanelDomainInterner | None = None,
) -> dict[str, PanelValue]:
    """Normalize one keyed wide frame into values sharing one domain."""
    if df.empty:
        raise ValueError("Cannot build PanelValue from an empty dataframe.")
    normalized_columns = [str(column) for column in value_columns]
    if not normalized_columns or len(set(normalized_columns)) != len(normalized_columns):
        raise ValueError("value_columns must contain unique column names.")
    required = {date_col, instrument_col, *normalized_columns}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Long dataframe missing columns: {sorted(missing)}")

    work = df[[date_col, instrument_col, *normalized_columns]].copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work[instrument_col] = work[instrument_col].astype(str).str.strip()
    duplicate = work.duplicated([date_col, instrument_col], keep=False)
    if duplicate.any():
        sample = work.loc[duplicate, [date_col, instrument_col]].head(5).to_dict("records")
        raise ValueError(f"Duplicate (datetime, instrument) rows found: {sample}")

    panel_dates = (
        pd.DatetimeIndex(pd.to_datetime(dates), name="datetime")
        if dates is not None
        else pd.DatetimeIndex(sorted(work[date_col].dropna().unique()), name="datetime")
    )
    panel_instruments = (
        pd.Index([str(value).strip() for value in instruments], name="instrument")
        if instruments is not None
        else pd.Index(sorted(work[instrument_col].dropna().unique()), name="instrument")
    )
    rows = panel_instruments.get_indexer(work[instrument_col])
    columns = panel_dates.get_indexer(pd.DatetimeIndex(work[date_col]))
    in_panel = (rows >= 0) & (columns >= 0)
    observation_mask = np.zeros((len(panel_instruments), len(panel_dates)), dtype=bool)
    observation_mask[rows[in_panel], columns[in_panel]] = True
    domain = PanelDomain(panel_dates, panel_instruments, observation_mask)
    if interner is not None:
        domain = interner.intern(domain)

    values_by_column: dict[str, PanelValue] = {}
    for column in normalized_columns:
        matrix = np.full(domain.shape, np.nan, dtype=np.float64)
        numeric = pd.to_numeric(work[column], errors="coerce").to_numpy(dtype=np.float64)
        matrix[rows[in_panel], columns[in_panel]] = numeric[in_panel]
        values_by_column[column] = PanelValue(domain, matrix)
    return values_by_column


def panel_value_from_long(
    df: pd.DataFrame,
    *,
    value_column: str = "value",
    date_col: str = "datetime",
    instrument_col: str = "instrument",
    dates: pd.DatetimeIndex | None = None,
    instruments: pd.Index | None = None,
    interner: PanelDomainInterner | None = None,
) -> PanelValue:
    """Normalize one keyed value frame at an external boundary."""
    return panel_values_from_long(
        df,
        value_columns=[value_column],
        date_col=date_col,
        instrument_col=instrument_col,
        dates=dates,
        instruments=instruments,
        interner=interner,
    )[str(value_column)]


def align_panel_values(
    left: PanelValue,
    right: PanelValue,
    *,
    how: Literal["outer_union", "inner_intersection"],
    interner: PanelDomainInterner | None = None,
) -> AlignedPanelValues:
    """Align two immutable values under the run-level panel policy.

    The alignment policy decides the output keys, which become the clock of
    any rolling node above.  It never makes a side defined where it was not:
    each side keeps its own definedness, false on keys it lacks, so an
    ``outer_union`` key present on one side only is undefined on the other.
    """
    if how not in {"outer_union", "inner_intersection"}:
        raise ValueError(f"Unsupported panel alignment: {how!r}.")
    if left.domain is right.domain:
        return AlignedPanelValues(
            left.domain,
            left.values,
            right.values,
            left.observation_mask,
            right.observation_mask,
            left.defined,
            right.defined,
        )

    if how == "outer_union":
        dates = left.domain.dates.union(right.domain.dates).sort_values()
        instruments = pd.Index(
            sorted(set(left.domain.instruments) | set(right.domain.instruments)),
            name="instrument",
        )
    else:
        dates = left.domain.dates.intersection(right.domain.dates).sort_values()
        instruments = pd.Index(
            sorted(set(left.domain.instruments) & set(right.domain.instruments)),
            name="instrument",
        )

    left_values, left_mask, left_defined = _reindex_panel_value(left, dates, instruments)
    right_values, right_mask, right_defined = _reindex_panel_value(right, dates, instruments)
    output_mask = left_mask | right_mask if how == "outer_union" else left_mask & right_mask
    left_values[~output_mask] = np.nan
    right_values[~output_mask] = np.nan
    left_mask &= output_mask
    right_mask &= output_mask
    left_defined &= output_mask
    right_defined &= output_mask
    domain = PanelDomain(dates, instruments, output_mask)
    if interner is not None:
        domain = interner.intern(domain)
    return AlignedPanelValues(
        domain,
        left_values,
        right_values,
        left_mask,
        right_mask,
        left_defined,
        right_defined,
    )


def crop_panel_value(
    value: PanelValue,
    *,
    start_time: str | pd.Timestamp,
    end_time: str | pd.Timestamp,
    interner: PanelDomainInterner | None = None,
) -> PanelValue:
    """Crop a value in panel form before any public long materialization."""
    start = pd.Timestamp(start_time)
    end = pd.Timestamp(end_time)
    if start > end:
        raise ValueError(f"start_time must not be after end_time: {start!s} > {end!s}.")
    selected = (value.domain.dates >= start) & (value.domain.dates <= end)
    domain = PanelDomain(
        value.domain.dates[selected],
        value.domain.instruments,
        value.observation_mask[:, selected],
    )
    if interner is not None:
        domain = interner.intern(domain)
    defined = None if value.defined_mask is None else value.defined_mask[:, selected]
    return PanelValue(domain, value.values[:, selected], defined)


def fixed_panel_from_long(
    df: pd.DataFrame,
    *,
    field_columns: list[str],
    date_col: str = "datetime",
    instrument_col: str = "instrument",
    dates: pd.DatetimeIndex | None = None,
    instruments: pd.Index | None = None,
    masks: dict[str, np.ndarray] | None = None,
    metadata: dict[str, Any] | None = None,
) -> FixedPanel:
    """Pivot a long dataframe into a fixed ``instrument x date`` panel."""
    values_by_field = panel_values_from_long(
        df,
        value_columns=field_columns,
        date_col=date_col,
        instrument_col=instrument_col,
        dates=dates,
        instruments=instruments,
    )
    domain = next(iter(values_by_field.values())).domain
    normalized_masks = dict(masks or {})
    supplied_observation_mask = normalized_masks.get("observation_mask")
    if supplied_observation_mask is not None and not np.array_equal(
        np.asarray(supplied_observation_mask, dtype=bool), domain.observation_mask
    ):
        raise ValueError("observation_mask must exactly match the source dataframe keys.")
    normalized_masks["observation_mask"] = domain.observation_mask

    return FixedPanel(
        fields={name: value.values.copy() for name, value in values_by_field.items()},
        dates=domain.dates,
        instruments=domain.instruments,
        masks=normalized_masks,
        metadata=metadata or {},
    )


def fixed_panel_to_long(
    panel: FixedPanel,
    values: np.ndarray,
    *,
    value_name: str = "factor_value",
    dropna: bool = False,
    observation_only: bool = False,
) -> pd.DataFrame:
    """Melt a fixed-shape value matrix back to ``datetime/instrument/value``.

    With ``observation_only=True``, emit only keys that existed in the source
    long panel.  This is distinct from ``dropna``: a source key whose computed
    value is missing remains in the output unless ``dropna`` is also set.
    """
    matrix = _as_float_matrix(values, name=value_name, expected_shape=panel.shape)
    if observation_only:
        if "observation_mask" not in panel.masks:
            raise ValueError("observation_only requires panel mask 'observation_mask'.")
        rows, columns = np.nonzero(panel.mask("observation_mask"))
        out = pd.DataFrame(
            {
                "instrument": panel.instruments.to_numpy(dtype=str)[rows],
                "datetime": panel.dates.to_numpy()[columns],
                value_name: matrix[rows, columns],
            }
        )
    else:
        out = pd.DataFrame(
            {
                "instrument": np.repeat(panel.instruments.to_numpy(dtype=str), panel.num_dates),
                "datetime": np.tile(panel.dates.to_numpy(), panel.num_instruments),
                value_name: matrix.reshape(-1),
            }
        )
    out["datetime"] = pd.to_datetime(out["datetime"])
    if dropna:
        out = out.dropna(subset=[value_name])
    return out.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def _reindex_panel_value(
    value: PanelValue,
    dates: pd.DatetimeIndex,
    instruments: pd.Index,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.full((len(instruments), len(dates)), np.nan, dtype=np.float64)
    mask = np.zeros(values.shape, dtype=bool)
    defined = np.zeros(values.shape, dtype=bool)
    target_rows = instruments.get_indexer(value.domain.instruments)
    target_columns = dates.get_indexer(value.domain.dates)
    source_rows = np.flatnonzero(target_rows >= 0)
    source_columns = np.flatnonzero(target_columns >= 0)
    if source_rows.size and source_columns.size:
        output_index = np.ix_(target_rows[source_rows], target_columns[source_columns])
        source_index = np.ix_(source_rows, source_columns)
        values[output_index] = value.values[source_index]
        mask[output_index] = value.observation_mask[source_index]
        defined[output_index] = value.defined[source_index]
    return values, mask, defined


def _same_panel_domain(left: PanelDomain, right: PanelDomain) -> bool:
    return (
        left.dates.equals(right.dates)
        and left.instruments.equals(right.instruments)
        and np.array_equal(left.observation_mask, right.observation_mask)
    )


def _panel_domain_fingerprint(
    dates: pd.DatetimeIndex,
    instruments: pd.Index,
    observation_mask: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(dates.asi8, dtype="<i8").tobytes())
    for instrument in instruments:
        encoded = str(instrument).encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
    digest.update(np.asarray(observation_mask.shape, dtype="<i8").tobytes())
    digest.update(np.packbits(observation_mask, bitorder="little").tobytes())
    return digest.hexdigest()


def _readonly(value: np.ndarray) -> np.ndarray:
    value.setflags(write=False)
    return value


def _as_float_matrix(
    value: np.ndarray,
    *,
    name: str,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != expected_shape:
        raise ValueError(f"Matrix {name!r} has shape {arr.shape}, expected {expected_shape}.")
    return arr


def _as_bool_matrix(
    value: np.ndarray,
    *,
    name: str,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    arr = np.asarray(value, dtype=bool)
    if arr.shape != expected_shape:
        raise ValueError(f"Mask {name!r} has shape {arr.shape}, expected {expected_shape}.")
    return arr


__all__ = [
    "AlignedPanelValues",
    "FixedPanel",
    "ObservedPanelValue",
    "PanelDomain",
    "PanelDomainInterner",
    "PanelValue",
    "align_panel_values",
    "crop_panel_value",
    "fixed_panel_from_long",
    "fixed_panel_to_long",
    "panel_value_from_long",
    "panel_values_from_long",
]
