from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from qlib.data.ops import EMA

# Verifies SPEC-0005; see specs/SPEC-0005-factor-evaluation-policy.md
pytestmark = pytest.mark.spec("SPEC-0005")


class _StaticFeature:
    def __init__(self, values: list[float]) -> None:
        self._values = pd.Series(values, dtype=np.float64)

    def load(self, *_args: object) -> pd.Series:
        return self._values.copy()


def _evaluate_qlib_ema(values: list[float], *, span: int = 3) -> pd.Series:
    # This intentionally probes Qlib's delegated operator rather than a local replica.
    operator = EMA(_StaticFeature(values), span)
    return operator._load_internal("TEST", 0, len(values) - 1)


def test_qlib_ema_uses_cumulative_valid_eligibility() -> None:
    leading_gap = _evaluate_qlib_ema([np.nan, np.nan, 1.0])
    assert leading_gap.iloc[:2].isna().all()
    assert leading_gap.iloc[2] == pytest.approx(1.0)

    long_gap = _evaluate_qlib_ema([1.0, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(long_gap.to_numpy(), np.ones(4))


def test_qlib_ema_emits_state_across_missing_rows() -> None:
    result = _evaluate_qlib_ema([1.0, 2.0, np.nan, np.nan])

    assert result.iloc[1] == pytest.approx(5.0 / 3.0)
    assert result.iloc[2] == pytest.approx(result.iloc[1])
    assert result.iloc[3] == pytest.approx(result.iloc[1])


def test_qlib_ema_decays_absolute_positions_across_gaps() -> None:
    result = _evaluate_qlib_ema([1.0, 2.0, np.nan, np.nan, 8.0])

    # With span=3 and adjust=True, aging the pre-gap weights gives 7 exactly.
    assert result.iloc[-1] == pytest.approx(7.0)
    hold_transition_result = 37.0 / 7.0
    assert not np.isclose(result.iloc[-1], hold_transition_result, rtol=0.0, atol=1e-12)
