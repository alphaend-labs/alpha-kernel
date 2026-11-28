from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from repo_env import REPO_ROOT


def _load_runner() -> Any:
    script = REPO_ROOT / "scripts" / "run_alpha150_equal_weight_portfolio.py"
    spec = importlib.util.spec_from_file_location("alpha150_equal_weight_runner", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeFunctionLib:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    @staticmethod
    def SEQUENCE(period: int) -> tuple[int, ...]:
        return tuple(range(1, period + 1))

    def REGBETA(
        self,
        values: Any,
        sequence: tuple[int, ...],
        period: int,
        *,
        n_jobs: int,
    ) -> str:
        self.calls.append(("beta", values, sequence, period, n_jobs))
        return "slope-result"

    def REGRESI(
        self,
        values: Any,
        sequence: tuple[int, ...],
        period: int,
        *,
        n_jobs: int,
    ) -> str:
        self.calls.append(("residual", values, sequence, period, n_jobs))
        return "residual-result"


def test_installs_slope_and_residual_from_alphaloop_regression_primitives() -> None:
    runner = _load_runner()
    function_lib = _FakeFunctionLib()

    installed = runner.install_alphaloop_operator_compatibility(function_lib)

    assert installed == ("SLOPE", "RESI", "TS_SKEW", "TS_KURT")
    assert function_lib.RESI("prices", 4) == "residual-result"
    assert function_lib.calls == [
        ("residual", "prices", (1, 2, 3, 4), 4, 1),
    ]


def test_operator_compatibility_does_not_replace_existing_operators() -> None:
    runner = _load_runner()
    function_lib = _FakeFunctionLib()
    existing_slope = lambda *_args: "existing"  # noqa: E731
    function_lib.SLOPE = existing_slope

    installed = runner.install_alphaloop_operator_compatibility(function_lib)

    assert installed == ("RESI", "TS_SKEW", "TS_KURT")
    assert function_lib.SLOPE is existing_slope


@pytest.mark.parametrize("method", ["rolling_ic", "rolling_rankic"])
def test_rolling_correlation_runner_rejects_unrealized_label_lag(method: str) -> None:
    runner = _load_runner()
    combination_cfg = {
        "method": method,
        "composite_id": method,
        "composite_name": method,
        "normalization": "qlib_cs_rank",
        "missing_policy": "neutral",
        "min_available_components": 1,
        "weight_estimation": {"label_availability_lag": 1},
    }
    backtest_cfg = {"horizon": "1d", "execution": {"trade_delay": 1}}

    with pytest.raises(ValueError, match="leak an unrealized target"):
        runner.build_factor_combination(
            [],
            Path("unused"),
            calculator=None,
            signal_universe=pd.DataFrame(),
            estimation_panel=pd.DataFrame(),
            combination_cfg=combination_cfg,
            backtest_cfg=backtest_cfg,
        )


def test_rankic_runner_parses_day_horizon() -> None:
    runner = _load_runner()

    assert runner._parse_horizon_days("1d") == 1
    assert runner._parse_horizon_days("10D") == 10
    with pytest.raises(ValueError, match="day horizon"):
        runner._parse_horizon_days("weekly")


def test_market_normalization_preserves_values_by_key() -> None:
    runner = _load_runner()
    index = pd.MultiIndex.from_product(
        [["SH600000", "SH600004"], pd.to_datetime(["2022-01-04", "2022-01-05"])],
        names=["instrument", "datetime"],
    )
    values = pd.Series(range(4), index=index, dtype=float)
    expected = {
        (pd.Timestamp(datetime), instrument): value
        for (instrument, datetime), value in values.items()
    }

    out = runner.normalize_market_object_preserving_values(values)

    assert out.index.is_monotonic_increasing
    assert out.to_dict() == expected


def test_legacy_range_break_expression_is_upgraded() -> None:
    runner = _load_runner()
    fixed = runner.normalize_alpha150_expression("85", runner.LEGACY_RANGE_BREAK_VOL_EXPRESSION)
    assert fixed == runner.FIXED_RANGE_BREAK_VOL_EXPRESSION
    assert "$close > TS_MAX(DELAY($close, 1), 10)" in fixed


def test_versioned_cache_contract_is_created_and_enforced(
    tmp_path: Path,
) -> None:
    runner = _load_runner()
    provider = tmp_path / "qlib"
    cache_dir = runner.prepare_versioned_cache_dir(
        tmp_path / "cache",
        provider_uri=provider,
        warmup_start="2016-01-01",
        execution_end_date="2025-12-31",
        create=True,
    )

    assert cache_dir == tmp_path / "cache" / runner.CACHE_SCHEMA_VERSION
    assert (
        runner.resolve_versioned_cache_dir(tmp_path / "cache" / "alphaloop_market_index_v2")
        == cache_dir
    )
    assert (cache_dir / runner.CACHE_MANIFEST_NAME).is_file()
    assert (
        runner.prepare_versioned_cache_dir(
            tmp_path / "cache",
            provider_uri=provider,
            warmup_start="2016-01-01",
            execution_end_date="2025-12-31",
            create=False,
        )
        == cache_dir
    )

    with pytest.raises(ValueError, match="Cache contract mismatch"):
        runner.prepare_versioned_cache_dir(
            tmp_path / "cache",
            provider_uri=provider,
            warmup_start="2016-01-01",
            execution_end_date="2024-12-31",
            create=False,
        )


def test_vectorized_ts_skew_matches_scipy_biased_definition() -> None:
    from scipy.stats import skew as scipy_skew

    runner = _load_runner()
    function_lib = _FakeFunctionLib()
    runner.install_alphaloop_operator_compatibility(function_lib)
    index = pd.MultiIndex.from_product(
        [["SH600000", "SH600004"], pd.date_range("2022-01-01", periods=6)],
        names=["instrument", "datetime"],
    )
    values = pd.Series([1, 2, 4, 8, 16, 32, 3, 2, 7, 5, 11, 13], index=index, dtype=float)
    expected = values.groupby("instrument").transform(
        lambda group: group.rolling(4, min_periods=3).apply(
            lambda window: scipy_skew(window, bias=True), raw=True
        )
    )
    actual = function_lib.TS_SKEW(values, 4)
    pd.testing.assert_series_equal(actual, expected, rtol=1e-12, atol=1e-12)


def test_vectorized_ts_kurt_matches_scipy_biased_fisher_definition() -> None:
    from scipy.stats import kurtosis as scipy_kurtosis

    runner = _load_runner()
    function_lib = _FakeFunctionLib()
    runner.install_alphaloop_operator_compatibility(function_lib)
    index = pd.MultiIndex.from_product(
        [["SH600000", "SH600004"], pd.date_range("2022-01-01", periods=6)],
        names=["instrument", "datetime"],
    )
    values = pd.Series([1, 2, 4, 8, 16, 32, 3, 2, 7, 5, 11, 13], index=index, dtype=float)
    expected = values.groupby("instrument").transform(
        lambda group: group.rolling(4, min_periods=4).apply(
            lambda window: scipy_kurtosis(window, fisher=True, bias=True), raw=True
        )
    )
    actual = function_lib.TS_KURT(values, 4)
    pd.testing.assert_series_equal(actual, expected, rtol=1e-10, atol=1e-10)


def test_vectorized_slope_matches_windowed_least_squares() -> None:
    import numpy as np

    runner = _load_runner()
    function_lib = _FakeFunctionLib()
    runner.install_alphaloop_operator_compatibility(function_lib)
    index = pd.MultiIndex.from_product(
        [["SH600000", "SH600004"], pd.date_range("2022-01-01", periods=6)],
        names=["instrument", "datetime"],
    )
    values = pd.Series([1, 2, 4, 8, 16, 32, 3, 2, 7, 5, 11, 13], index=index, dtype=float)
    x = np.arange(1, 5, dtype=float)
    expected = values.groupby("instrument").transform(
        lambda group: group.rolling(4).apply(
            lambda window: np.linalg.lstsq(np.column_stack([x, np.ones(4)]), window, rcond=None)[0][
                0
            ],
            raw=True,
        )
    )
    actual = function_lib.SLOPE(values, 4)
    pd.testing.assert_series_equal(actual, expected, rtol=1e-12, atol=1e-12)


def test_slope_preserves_missing_windows() -> None:
    import numpy as np

    runner = _load_runner()
    function_lib = _FakeFunctionLib()
    runner.install_alphaloop_operator_compatibility(function_lib)
    index = pd.MultiIndex.from_product(
        [["SH600000"], pd.date_range("2022-01-01", periods=7)],
        names=["instrument", "datetime"],
    )
    values = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0], index=index)

    actual = function_lib.SLOPE(values, 3)

    assert actual.iloc[:5].isna().all()
    assert actual.iloc[5:].notna().all()


def test_execution_panel_reads_configured_target_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _load_runner()
    captured: dict[str, Any] = {}

    def fake_read_parquet(path: Any, *, columns: list[str]) -> pd.DataFrame:
        captured["columns"] = columns
        return pd.DataFrame(
            {
                column: pd.to_datetime(["2022-01-03"]) if column == "datetime" else [0]
                for column in columns
            }
        )

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
    result = runner._read_execution_panel(
        "panel.parquet",
        start_date="2022-01-01",
        execution_end_date="2022-01-31",
        target_cols="custom_target",
    )

    assert "custom_target" in captured["columns"]
    assert "label_1d" not in captured["columns"]
    assert "custom_target" in result.columns


def test_runner_dispatches_rolling_ic(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _load_runner()
    sentinel = object()
    captured: dict[str, Any] = {}

    def fake_builder(*args: Any, **kwargs: Any) -> object:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(runner, "build_rolling_ic_weighted_factor", fake_builder)
    combination_cfg = {
        "method": "rolling_ic",
        "composite_id": "ic",
        "composite_name": "IC",
        "normalization": "qlib_cs_rank",
        "missing_policy": "neutral",
        "min_available_components": 1,
        "min_active_components": 2,
        "weight_estimation": {
            "label_availability_lag": 2,
            "rolling_window": 20,
            "min_periods": 10,
        },
    }
    result = runner.build_factor_combination(
        [],
        Path("unused"),
        calculator=None,
        signal_universe=pd.DataFrame(),
        estimation_panel=pd.DataFrame(),
        combination_cfg=combination_cfg,
        backtest_cfg={"horizon": "1d", "execution": {"trade_delay": 1}},
    )

    assert result is sentinel
    assert captured["kwargs"]["rolling_window"] == 20
    assert captured["kwargs"]["min_periods"] == 10
    assert captured["kwargs"]["label_availability_lag"] == 2
    assert captured["kwargs"]["min_active_components"] == 2
