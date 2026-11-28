"""Serve raw ``$field`` leaves from a caller-owned DataFrame (internal #427).

``evaluate_factor_batch(qlib_evaluator=...)`` lets the caller replace the
Qlib provider.  The kernel asks that callable for every expression it routes
across the Qlib boundary.  Under the default ``provider_extended_window``
history policy that includes whole operator calls (``Mean($close, 5)``),
which only a Qlib expression engine can answer.  Under
``history_policy="instrument_observation_continuity"`` every runnable
operator is materialized locally and only bare field leaves cross the
boundary, so a plain table of market data is enough.  ``get_kernel_capabilities``
reports which operators are in which situation
(``requires_qlib_expression_engine``).

This adapter answers exactly the leaves and refuses anything else with an
error that names the reason, so a factor never silently reads values the
table does not hold.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import pandas as pd

from ..specs import FactorRunSpec

_FIELD_LEAF = re.compile(r"^\$([A-Za-z_][A-Za-z0-9_]*)$")
_KEY_COLUMNS = ("datetime", "instrument")


def field_frame_evaluator(
    market: pd.DataFrame,
) -> Callable[[str, FactorRunSpec], pd.DataFrame]:
    """Return a ``qlib_evaluator`` that serves ``$field`` leaves from ``market``.

    ``market`` is long format: ``datetime``, ``instrument`` and one column per
    field, named either ``close`` or ``$close``.  Each request is cut to the
    ``[start_time, end_time]`` window of the run spec the kernel passes, the
    same window a Qlib provider would serve.
    """
    missing = [column for column in _KEY_COLUMNS if column not in market.columns]
    if missing:
        raise ValueError(f"market frame is missing key columns {missing}.")
    frame = market.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["instrument"] = frame["instrument"].astype(str).str.strip()
    if frame.duplicated(list(_KEY_COLUMNS)).any():
        raise ValueError("market frame has duplicate (datetime, instrument) rows.")
    columns: dict[str, object] = {}
    for column in frame.columns:
        if column in _KEY_COLUMNS:
            continue
        name = str(column).lstrip("$").lower()
        if name in columns:
            # ``close`` and ``$close`` (or ``Close``) would both serve
            # ``$close``; refuse rather than let one silently win.
            raise ValueError(
                f"market frame columns {columns[name]!r} and {column!r} both name field ${name}."
            )
        columns[name] = column

    def evaluate(expression: str, run_spec: FactorRunSpec) -> pd.DataFrame:
        match = _FIELD_LEAF.match(str(expression).strip())
        if match is None:
            raise ValueError(
                f"{expression!r} is not a bare field: it needs a Qlib expression engine "
                "(capability condition requires_qlib_expression_engine). Evaluate with "
                "history_policy='instrument_observation_continuity' to compute every "
                "runnable operator locally, or pass a Qlib-backed evaluator."
            )
        name = match.group(1).lower()
        column = columns.get(name)
        if column is None:
            raise KeyError(f"market frame has no column for field ${name}.")
        start = pd.Timestamp(run_spec.start_time)
        end = pd.Timestamp(run_spec.end_time)
        window = frame.loc[frame["datetime"].between(start, end), [*_KEY_COLUMNS, column]]
        return window.rename(columns={column: "value"}).reset_index(drop=True)

    return evaluate


__all__ = ["field_frame_evaluator"]
