"""Check the immutable Internal issue #240 reconciliation evidence.

The original numerical replay is available in the code history before
retirement. These checks guard the manifest, every table, and the removed API
option.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from factor_kernel.portfolio.engine import run_portfolio_backtest

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "portfolio_forward_return_reconciliation"
MANIFEST_PATH = FIXTURES_DIR / "manifest.json"


def _load_manifest() -> dict[str, Any]:
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


MANIFEST = _load_manifest()


@dataclass(frozen=True)
class TableContract:
    """Exhaustive comparison contract for one reconciliation table."""

    table_name: str
    required_columns: tuple[str, ...]
    optional_audit_columns: tuple[str, ...] = ()
    key_columns: tuple[str, ...] = ()
    exact_columns: tuple[str, ...] = ()
    cash_columns: tuple[str, ...] = ()
    execution_columns: tuple[str, ...] = ()
    diagnostic_columns: tuple[str, ...] = ()


CASH_ROOT_COLUMNS = {
    ("account", "cash_end"),
    ("account", "top_turnover"),
    ("account", "trading_cost"),
}

# Signal diagnostics are derived statistics: the NumPy engine computes the overlap
# correlation with ``np.corrcoef`` while the legacy baseline used pandas ``.corr()``.
# The two summation orders differ by 1 ULP on arm64 (macOS) while matching bit-for-bit
# on x86-64 Linux, so these columns are compared with an absolute tolerance instead of
# ``check_exact=True``. The tolerance is far below any real diagnostic drift.
DIAGNOSTIC_ATOL = 1.0e-12


def _assert_diagnostic_close(current: pd.Series, golden: pd.Series, *, label: str) -> None:
    """Compare one derived diagnostic column under DIAGNOSTIC_ATOL without losing dtype.

    ``to_numpy(dtype=float)`` would silently upcast a float32 column, so the storage
    dtype is asserted before the numeric comparison. NaN positions must still match
    exactly: ``equal_nan`` only pairs NaN with NaN, never NaN with a number.
    """
    assert current.dtype == golden.dtype, (
        f"{label} dtype changed: current={current.dtype} != golden={golden.dtype}"
    )
    np.testing.assert_allclose(
        current.to_numpy(dtype=float),
        golden.to_numpy(dtype=float),
        atol=DIAGNOSTIC_ATOL,
        rtol=0.0,
        equal_nan=True,
        err_msg=f"{label}; allowed_atol={DIAGNOSTIC_ATOL}",
    )


TABLE_CONTRACTS: dict[str, TableContract] = {
    "target_weights": TableContract(
        table_name="target_weights",
        required_columns=(
            "signal_date",
            "execution_date",
            "instrument",
            "pred",
            "rank",
            "target_weight",
        ),
        key_columns=("signal_date", "execution_date", "instrument"),
        exact_columns=("signal_date", "execution_date", "instrument", "pred", "rank"),
        cash_columns=("target_weight",),
    ),
    "orders": TableContract(
        table_name="orders",
        required_columns=(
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
        ),
        optional_audit_columns=("buy_priority", "execution_sequence"),
        key_columns=("signal_date", "execution_date", "instrument"),
        exact_columns=("signal_date", "execution_date", "instrument"),
        cash_columns=(
            "prev_weight",
            "target_weight",
            "delta_weight",
            "prev_notional",
            "target_notional",
            "delta_notional",
            "side",
        ),
    ),
    "fills": TableContract(
        table_name="fills",
        required_columns=(
            "signal_date",
            "execution_date",
            "instrument",
            "side",
            "prev_weight",
            "target_weight",
            "delta_weight",
            "fill_weight",
            "fill_notional",
            "fill_amount",
            "fill_price",
            "trade_factor",
            "trade_unit",
            "cost_bps",
            "commission_cost",
            "slippage_cost",
            "total_cost",
            "status",
            "execution_sequence",
        ),
        optional_audit_columns=(
            "adv_notional",
            "participation_rate",
            "impact_bps",
            "impact_cost",
        ),
        key_columns=("signal_date", "execution_date", "instrument"),
        exact_columns=(
            "signal_date",
            "execution_date",
            "instrument",
            "fill_price",
            "trade_unit",
        ),
        cash_columns=(
            "side",
            "prev_weight",
            "target_weight",
            "delta_weight",
            "fill_weight",
            "fill_notional",
            "fill_amount",
            "trade_factor",
            "cost_bps",
            "commission_cost",
            "slippage_cost",
            "total_cost",
            "status",
        ),
        execution_columns=("execution_sequence",),
    ),
    "holdings": TableContract(
        table_name="holdings",
        required_columns=(
            "datetime",
            "signal_date",
            "execution_date",
            "return_end_date",
            "instrument",
            "end_notional",
            "end_weight",
            "realized_return",
            "missing_return",
        ),
        key_columns=("signal_date", "execution_date", "return_end_date", "instrument"),
        exact_columns=(
            "datetime",
            "signal_date",
            "execution_date",
            "return_end_date",
            "instrument",
            "realized_return",
            "missing_return",
        ),
        cash_columns=("end_notional", "end_weight"),
    ),
    "account": TableContract(
        table_name="account",
        required_columns=(
            "datetime",
            "signal_date",
            "execution_date",
            "return_end_date",
            "strategy_mode",
            "nav_before",
            "gross_nav_end",
            "nav_end",
            "cash_end",
            "gross_exposure_end",
            "gross_return",
            "top_return",
            "benchmark_return",
            "top_excess_return",
            "bottom_return",
            "spread_return",
            "top_turnover",
            "trading_cost",
            "cost_drag",
            "missing_return_count",
            "signal_rank_score_overlap_corr",
            "signal_rank_score_churn",
        ),
        key_columns=("signal_date", "execution_date", "return_end_date"),
        exact_columns=(
            "datetime",
            "signal_date",
            "execution_date",
            "return_end_date",
            "strategy_mode",
            "benchmark_return",
            "bottom_return",
            "spread_return",
            "missing_return_count",
        ),
        diagnostic_columns=(
            "signal_rank_score_overlap_corr",
            "signal_rank_score_churn",
        ),
        cash_columns=(
            "nav_before",
            "gross_nav_end",
            "nav_end",
            "cash_end",
            "gross_exposure_end",
            "gross_return",
            "top_return",
            "top_excess_return",
            "top_turnover",
            "trading_cost",
            "cost_drag",
        ),
    ),
}

EXPECTED_CASH_COLUMNS = {
    "target_weights": {"target_weight"},
    "orders": {
        "prev_weight",
        "target_weight",
        "delta_weight",
        "prev_notional",
        "target_notional",
        "delta_notional",
        "side",
    },
    "fills": {
        "side",
        "prev_weight",
        "target_weight",
        "delta_weight",
        "fill_weight",
        "fill_notional",
        "fill_amount",
        "trade_factor",
        "cost_bps",
        "commission_cost",
        "slippage_cost",
        "total_cost",
        "status",
    },
    "holdings": {"end_notional", "end_weight"},
    "account": {
        "nav_before",
        "gross_nav_end",
        "nav_end",
        "cash_end",
        "gross_exposure_end",
        "gross_return",
        "top_return",
        "top_excess_return",
        "top_turnover",
        "trading_cost",
        "cost_drag",
    },
}


@pytest.fixture(scope="module")
def deterministic_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic synthetic panel matching manifest schema version 1.0.0."""
    dates = pd.date_range("2024-01-01", periods=15, freq="B").strftime("%Y-%m-%d").tolist()
    instruments = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]

    pred_rows: list[dict[str, Any]] = []
    market_rows: list[dict[str, Any]] = []

    for i, dt in enumerate(dates):
        for j, inst in enumerate(instruments):
            score = round(float(np.sin(i * 0.5 + j * 1.2)), 14)
            pred_rows.append(
                {
                    "datetime": dt,
                    "instrument": inst,
                    "split": "test",
                    "horizon": "1d",
                    "pred": score,
                    "target": 0.0,
                    "model_name": "test",
                    "run_id": "test",
                }
            )

            base_p = 10.0 + (j + 1) * 2.0 + (i % 5) * 0.2
            open_p = base_p
            close_p = round(base_p * (1.0 + float(np.cos(i * 0.3 + j)) * 0.02), 14)
            prev_close = base_p * 0.99

            is_st = inst == "FFF" and i >= 5
            is_limit_up = inst == "DDD" and i == 3
            is_limit_down = inst == "CCC" and i == 4
            is_suspended = inst == "BBB" and i == 6

            vol = 0.0 if is_suspended else 10_000.0
            amt = 0.0 if is_suspended else 100_000.0
            trade_factor = 1.0

            market_rows.append(
                {
                    "datetime": dt,
                    "instrument": inst,
                    "open": open_p,
                    "close": close_p,
                    "previous_close": prev_close,
                    "volume": vol,
                    "amount": amt,
                    "is_st_flag": is_st,
                    "is_limit_up_flag": is_limit_up,
                    "is_limit_down_flag": is_limit_down,
                    "is_suspended_flag": is_suspended,
                    "trade_factor": trade_factor,
                }
            )

    return pd.DataFrame(pred_rows), pd.DataFrame(market_rows)


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.spec("SPEC-0009")
def test_reconciliation_manifest_integrity() -> None:
    """Verify that the reconciliation manifest exists, matches fixtures and is tamper-free."""
    assert MANIFEST_PATH.exists()
    assert MANIFEST["schema_version"] == "1.0.0"
    # baseline_commit is a commit of the internal repository, recorded as provenance only.
    assert MANIFEST["baseline_commit"] == "d4556920922c6c5de63f6ccf2882e54a0cab9779"
    # The generator itself stays in the internal repository (it replays an internal commit).
    assert MANIFEST["generator"].startswith("scripts/")
    assert MANIFEST["generation_command"] == f"uv run python {MANIFEST['generator']}"
    assert MANIFEST["source"] == {
        "mode": "git_archive",
        "tree_sha256": "1fdab48b8a86b4121de8303be2557bee41ad29be0aac9cb2fcedf15e6fa56aec",
    }
    assert set(MANIFEST["environment"]) == {"python", "pandas", "numpy", "pyarrow"}
    assert len(MANIFEST["scenarios"]) == 13

    # Bidirectional scenario directory check
    disk_scenarios = {p.name for p in FIXTURES_DIR.iterdir() if p.is_dir()}
    manifest_scenarios = set(MANIFEST["scenarios"].keys())
    assert disk_scenarios == manifest_scenarios, (
        f"Fixture directories mismatch: disk={disk_scenarios} vs manifest={manifest_scenarios}"
    )

    required_tables = {
        "target_weights.parquet",
        "orders.parquet",
        "fills.parquet",
        "holdings.parquet",
        "account.parquet",
    }

    for scenario_name, sc_info in MANIFEST["scenarios"].items():
        sc_dir = FIXTURES_DIR / scenario_name
        assert sc_dir.is_dir(), f"Missing scenario dir: {sc_dir}"

        # Bidirectional file check per scenario
        disk_files = {p.name for p in sc_dir.glob("*.parquet")}
        declared_files = set(sc_info["files"].keys())
        assert disk_files == declared_files == required_tables, (
            f"Scenario {scenario_name} files mismatch: disk={disk_files}, declared={declared_files}"
        )

        for filename in required_tables:
            file_path = sc_dir / filename
            file_meta = sc_info["files"][filename]

            # 1. SHA-256 integrity verification
            actual_sha = _compute_file_sha256(file_path)
            assert actual_sha == file_meta["sha256"], (
                f"SHA-256 mismatch for {scenario_name}/{filename}: actual {actual_sha} != manifest {file_meta['sha256']}"
            )

            # 2. Metadata verification (rows, columns)
            parquet_meta = pq.read_metadata(file_path)
            parquet_schema = pq.read_schema(file_path)
            assert parquet_meta.num_rows == file_meta["rows"], (
                f"Row count mismatch for {scenario_name}/{filename}: {parquet_meta.num_rows} != {file_meta['rows']}"
            )
            assert list(parquet_schema.names) == file_meta["columns"], (
                f"Columns mismatch for {scenario_name}/{filename}"
            )

            # 3. Dtype verification if present
            if "dtypes" in file_meta:
                df = pd.read_parquet(file_path)
                for col_name, expected_dtype in file_meta["dtypes"].items():
                    assert str(df[col_name].dtype) == expected_dtype, (
                        f"Dtype mismatch for {scenario_name}/{filename} col {col_name}: "
                        f"{df[col_name].dtype} != {expected_dtype}"
                    )

        # 4. Parameters verification
        assert "construction_method" in sc_info["kwargs"]
        assert "top_k" in sc_info["kwargs"]


def _financial_tolerance(*values: Any) -> float:
    scale = 1.0
    for value in values:
        array = np.asarray(value, dtype=float)
        finite = np.abs(array[np.isfinite(array)])
        if finite.size:
            scale = max(scale, float(finite.max()))
    return 1.0e-7 + 1.0e-11 * scale


def _assert_financial_close(actual: Any, expected: Any, *, label: str) -> None:
    atol = _financial_tolerance(actual, expected)
    np.testing.assert_allclose(
        actual,
        expected,
        atol=atol,
        rtol=0.0,
        equal_nan=True,
        err_msg=f"{label}; allowed_atol={atol}",
    )


@pytest.mark.spec("SPEC-0020")
def test_frozen_all_trades_open_is_rejected(deterministic_panel) -> None:
    """The all_trades_open fixture records a historically invalid accounting combination."""
    kwargs = MANIFEST["scenarios"]["all_trades_open"]["kwargs"]
    assert kwargs["entry_price"] == "open"
    with pytest.raises(TypeError, match="accounting_profile"):
        run_portfolio_backtest(*deterministic_panel, accounting_profile="forward_return", **kwargs)


@pytest.mark.spec("SPEC-0009")
def test_diagnostic_tolerance_boundary_dtype_and_nan_positions() -> None:
    """Pin the diagnostic tolerance edge, the dtype guard, and NaN-position equality."""
    golden = pd.Series([0.0, 0.25, np.nan, 0.94285714285714284], dtype="float64")

    # Below the tolerance passes; an order of magnitude above it fails.
    _assert_diagnostic_close(golden + 0.5 * DIAGNOSTIC_ATOL, golden, label="within")
    with pytest.raises(AssertionError, match="allowed_atol"):
        _assert_diagnostic_close(golden + 10.0 * DIAGNOSTIC_ATOL, golden, label="above")

    # The observed cross-implementation gap (1 ULP near 1.0) stays well inside.
    assert np.spacing(1.0) < DIAGNOSTIC_ATOL

    # A NaN turning into a number, or the reverse, is never inside the tolerance.
    nan_to_value = golden.copy()
    nan_to_value.iloc[2] = 0.0
    with pytest.raises(AssertionError):
        _assert_diagnostic_close(nan_to_value, golden, label="nan_to_value")
    with pytest.raises(AssertionError):
        _assert_diagnostic_close(golden, nan_to_value, label="value_to_nan")

    # float32 storage would be upcast by ``to_numpy(dtype=float)``; the dtype guard
    # rejects it even when every value round-trips inside the tolerance.
    with pytest.raises(AssertionError, match="dtype changed"):
        _assert_diagnostic_close(golden.astype("float32"), golden, label="dtype")


@pytest.mark.spec("SPEC-0009")
def test_diagnostic_columns_are_float64_in_every_fixture() -> None:
    """The dtype guard only bites if the frozen fixtures agree on one storage dtype."""
    diagnostic_columns = TABLE_CONTRACTS["account"].diagnostic_columns
    assert diagnostic_columns
    for scenario_name, sc_info in MANIFEST["scenarios"].items():
        dtypes = sc_info["files"]["account.parquet"]["dtypes"]
        for column in diagnostic_columns:
            assert dtypes[column] == "float64", (
                f"{scenario_name}.account.{column} fixture dtype is {dtypes[column]}"
            )


def test_financial_tolerance_rejects_one_cent_at_1e8_scale() -> None:
    assert _financial_tolerance(1.0e8) < 0.01
    with pytest.raises(AssertionError):
        _assert_financial_close(1.0e8 + 0.01, 1.0e8, label="cent-scale leak")
