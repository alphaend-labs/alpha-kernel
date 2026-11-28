"""Decision and public-entry regressions for the mistakenly merged PR401."""

from dataclasses import replace

import pandas as pd
import pytest

from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    run_daily_backtest,
)
from factor_kernel.portfolio.reference import (
    CausalReferenceValidationError,
    _build_field_audit,
    prepare_reference_panel,
)


def _inputs():
    execution = pd.DataFrame(
        [
            dict(datetime=day, instrument=code, open=10.0, close=10.0, amount=100_000.0)
            for day in pd.bdate_range("2024-01-02", periods=3)
            for code in ("AAA", "BBB")
        ]
    )
    reference = execution[["datetime", "instrument"]].assign(
        paused=False,
        has_bar=True,
        is_st=False,
        limit_exempt=False,
        limit_exempt_basis="none_bar_checked",
        high_limit=11.0,
        low_limit=9.0,
        open_raw=10.0,
        close_raw=10.0,
    )
    scores = execution[["datetime", "instrument"]].copy()
    scores["score"] = [2.0, 1.0, 1.0, 2.0, 2.0, 1.0]
    benchmark = execution[execution.instrument.eq("AAA")].assign(instrument="SH000300")
    return execution, reference, scores, benchmark


def _prepare(reference, execution=None):
    if execution is None:
        execution = _inputs()[0]
    return prepare_reference_panel(
        execution, reference, mode="required", limit_gate_mode="causal_open"
    )


@pytest.mark.parametrize("backend", ["pandas", "numpy"])
def test_public_entry_checked_and_unchecked_have_identical_trades(backend):
    execution, checked, scores, benchmark = _inputs()
    request = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/unused", market="csi500"),
        start_time="2024-01-02",
        end_time="2024-01-04",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
        backend="portfolio_v1",
        execution=DailyExecutionSpec(
            account=10_000,
            reference_mode="required",
            limit_gate_mode="causal_open",
            execution_backend=backend,
        ),
    )
    results = []
    for reference in [checked, checked.assign(limit_exempt_basis="none_unchecked")]:
        result = run_daily_backtest(
            request,
            scores,
            execution_panel=execution,
            reference_panel=reference,
            benchmark_panel=benchmark,
        )
        assert result.raw_indicator.fills.fill_amount.sum() > 0
        for name in ["orders", "fills", "holdings", "account"]:
            frame = getattr(result.raw_indicator, name)
            if results:
                pd.testing.assert_frame_equal(frame, getattr(results[0].raw_indicator, name))
        assert not result.manifest["reference"]["timing"]["availability_verified"]
        assert result.manifest["reference"]["limit_basis_validation"]["eligible_rows"] == 6
        results.append(result)
    # Future-valued bars may change valuation but cannot change the opening orders.
    changed_execution = execution.copy()
    changed_reference = checked.copy()
    final_session = execution.datetime.max()
    # Earlier-session closes are legitimately available for later decisions.
    # Mutate only the last session so the counterfactual concerns its own open.
    changed_execution.loc[execution.datetime.eq(final_session), "close"] = 20.0
    changed_execution["high"], changed_execution["low"] = 30.0, 1.0
    changed_reference.loc[checked.datetime.eq(final_session), "close_raw"] = 20.0
    changed = run_daily_backtest(
        request,
        scores,
        execution_panel=changed_execution,
        reference_panel=changed_reference,
        benchmark_panel=benchmark,
    )
    pd.testing.assert_frame_equal(changed.raw_indicator.orders, results[0].raw_indicator.orders)
    # The old close mode still accepts a source without the newly required basis.
    legacy = replace(request, execution=replace(request.execution, limit_gate_mode="legacy_close"))
    run_daily_backtest(
        legacy,
        scores,
        execution_panel=execution,
        reference_panel=checked.drop(columns="limit_exempt_basis"),
        benchmark_panel=benchmark,
    )


def test_causal_open_requires_full_reference_coverage_ratio() -> None:
    execution, reference, _, _ = _inputs()
    with pytest.raises(ValueError, match=r"reference_min_match_ratio must be exactly 1\.0"):
        DailyExecutionSpec(
            reference_mode="required",
            limit_gate_mode="causal_open",
            reference_min_match_ratio=0.5,
        )


@pytest.mark.parametrize(
    "basis,value,reason",
    [
        ("none_unchecked", True, "inconsistent_pair"),
        ("none_bar_checked", True, "inconsistent_pair"),
        ("vendor_sentinel", False, "inconsistent_pair"),
        ("listing_rule", False, "inconsistent_pair"),
        ("bar_breach", False, "inconsistent_pair"),
        ("bar_breach", True, "posterior_exemption"),
        ("none_bar_checked", pd.NA, "invalid_boolean"),
        ("none_unchecked", "not-a-bool", "invalid_boolean"),
        ("none_unchecked", 2, "invalid_boolean"),
        ("none_unchecked", [True, False], "invalid_boolean"),
        (None, False, "missing_basis"),
        ("", False, "missing_basis"),
        ("future_rule", False, "unknown_basis"),
    ],
)
def test_bad_input_retains_full_denominator_and_rejection_keys(basis, value, reason):
    execution, reference, _, _ = _inputs()
    reference["limit_exempt"] = reference.limit_exempt.astype(object)
    reference.at[0, "limit_exempt_basis"] = basis
    reference.at[0, "limit_exempt"] = value
    with pytest.raises(CausalReferenceValidationError) as error:
        _prepare(reference, execution)
    assert error.value.summary["execution_rows"] == 6
    assert error.value.summary["eligible_rows"] == 5
    assert error.value.summary["reason_counts"] == {reason: 1}
    assert error.value.summary["reason_counting"] == ("one primary reason per execution row")
    assert error.value.issues[["datetime", "instrument"]].equals(
        reference.iloc[:1][["datetime", "instrument"]]
    )
    assert error.value.issues.reason.tolist() == [reason]


@pytest.mark.parametrize("encoded", [False, 0, "false", "0", "no"])
def test_strict_boolean_encodings_do_not_use_python_truthiness(encoded):
    reference = _inputs()[1].assign(limit_exempt=encoded)
    output, _ = _prepare(reference)
    assert not output.is_limit_up_down_flag.any()


def test_missing_basis_and_reference_gaps_cannot_borrow_stale_inline_values():
    execution, reference, _, _ = _inputs()
    execution["limit_exempt_basis"] = "vendor_sentinel"
    with pytest.raises(CausalReferenceValidationError, match="missing_basis"):
        _prepare(reference.drop(columns="limit_exempt_basis"), execution)
    with pytest.raises(ValueError, match="reference coverage"):
        _prepare(reference.iloc[:-1], execution)
    with pytest.raises(ValueError, match="duplicate"):
        _prepare(pd.concat([reference, reference.iloc[:1]]), execution)


def test_unconsumed_reference_rows_do_not_change_execution_scope():
    execution, reference, _, _ = _inputs()
    extra = reference.iloc[:1].assign(
        instrument="UNUSED", limit_exempt_basis="bar_breach", limit_exempt=True
    )
    actual, audit = _prepare(pd.concat([reference, extra], ignore_index=True), execution)
    expected, _ = _prepare(reference, execution)
    actual.attrs.clear()
    expected.attrs.clear()
    pd.testing.assert_frame_equal(actual, expected)
    assert audit["total_rows"] == 6
    assert audit["limit_basis_validation"]["execution_rows"] == 6
    assert audit["limit_basis_validation"]["reason_counting"] == (
        "one primary reason per execution row"
    )


def test_guard_and_field_audit_agree_on_consistency_and_eligibility():
    execution, reference, _, _ = _inputs()
    reference["limit_exempt"] = reference.limit_exempt.astype(object)
    reference.loc[0, ["limit_exempt_basis", "limit_exempt"]] = ["bar_breach", True]
    reference.loc[1, ["limit_exempt_basis", "limit_exempt"]] = ["none_unchecked", True]
    reference.loc[2, "limit_exempt_basis"] = "unknown"
    audit = _build_field_audit(reference, field_sources={}, limit_gate_mode="causal_open")[
        "limit_exempt_basis"
    ]
    assert audit["known_basis_rows"] == 5
    assert audit["pair_consistent_rows"] == 4
    assert audit["causal_eligible_rows"] == audit["valid_rows"] == 3
    assert audit["invalid_rows"] == audit["fallback_rows"] == 3
    with pytest.raises(CausalReferenceValidationError) as error:
        _prepare(reference, execution)
    assert error.value.summary["eligible_rows"] == audit["valid_rows"]


@pytest.mark.parametrize("source", ["inline", "separate"])
def test_required_prices_and_status_remain_required(source):
    execution, reference, _, _ = _inputs()
    if source == "inline":
        execution = reference.copy()
        reference = None
    target = execution if reference is None else reference
    target.loc[0, "high_limit"] = None
    with pytest.raises(ValueError, match="high_limit/low_limit/open_raw"):
        _prepare(reference, execution)


def test_causal_missing_reference_is_complete_key_failure_with_full_ratio():
    execution, reference, _, _ = _inputs()
    with pytest.raises(CausalReferenceValidationError) as error:
        prepare_reference_panel(
            execution,
            reference.iloc[:-2],
            mode="required",
            limit_gate_mode="causal_open",
            min_match_ratio=1.0,
        )
    assert error.value.summary["execution_rows"] == 6
    assert error.value.summary["reason_counts"] == {"missing_reference": 2}
    assert error.value.issues.instrument.tolist() == ["AAA", "BBB"]


@pytest.mark.parametrize("minimum_ratio", [0.0, 0.5])
def test_causal_reference_helper_rejects_lower_match_ratio(minimum_ratio):
    execution, reference, _, _ = _inputs()
    with pytest.raises(
        ValueError,
        match=r"reference_min_match_ratio must be exactly 1\.0",
    ):
        prepare_reference_panel(
            execution,
            reference,
            mode="required",
            limit_gate_mode="causal_open",
            min_match_ratio=minimum_ratio,
        )


def test_legacy_close_retains_lower_match_ratio_semantics():
    execution, reference, _, _ = _inputs()
    output, stats = prepare_reference_panel(
        execution,
        reference,
        mode="required",
        limit_gate_mode="legacy_close",
        min_match_ratio=0.5,
    )
    assert len(output) == len(execution)
    assert stats["matched_rows"] == 6
    assert stats["matched_ratio"] == 1.0


def test_causal_engine_rejects_lower_match_ratio():
    from factor_kernel.portfolio.engine import run_portfolio_backtest

    execution, reference, scores, benchmark = _inputs()
    with pytest.raises(
        ValueError,
        match=r"causal_open limit gating requires reference_min_match_ratio=1\.0",
    ):
        run_portfolio_backtest(
            scores.rename(columns={"score": "pred"}).assign(target=0.0, horizon="1d"),
            execution,
            benchmark_panel_df=benchmark,
            construction_method="topk",
            top_k=1,
            drop_n=1,
            entry_price="open",
            reference_frame=reference,
            reference_mode="required",
            reference_min_match_ratio=0.5,
            limit_gate_mode="causal_open",
        )


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("paused", pd.NA, "invalid_status"),
        ("has_bar", "unknown", "invalid_status"),
        ("is_st", 2, "invalid_status"),
        ("open_raw", 0, "invalid_limit_price"),
        ("high_limit", 8, "invalid_limit_price"),
    ],
)
def test_status_and_price_failure_report_complete_denominator(field, value, reason):
    execution, reference, _, _ = _inputs()
    reference[field] = reference[field].astype(object)
    reference.loc[0, field] = value
    with pytest.raises(CausalReferenceValidationError) as error:
        _prepare(reference, execution)
    assert error.value.summary["execution_rows"] == 6
    assert error.value.summary["rejected_rows"] == 1
    assert error.value.summary["reason_counts"] == {reason: 1}
    assert error.value.issues.instrument.tolist() == ["AAA"]


@pytest.mark.parametrize("paused,has_bar", [(True, True), (False, False)])
def test_blocked_rows_cannot_skip_basis_pair_validation(paused, has_bar):
    execution, reference, _, _ = _inputs()
    reference.loc[0, ["paused", "has_bar", "limit_exempt", "limit_exempt_basis"]] = [
        paused,
        has_bar,
        True,
        "bar_breach",
    ]
    with pytest.raises(CausalReferenceValidationError) as error:
        _prepare(reference, execution)
    assert error.value.summary["execution_rows"] == 6
    assert error.value.summary["reason_counts"] == {"posterior_exemption": 1}


def test_primary_reasons_and_first_failed_stage_are_not_double_counted():
    execution, reference, _, _ = _inputs()
    reference["limit_exempt"] = reference.limit_exempt.astype(object)
    reference.loc[0, ["limit_exempt_basis", "limit_exempt", "high_limit"]] = [None, "bad", 0]
    reference.loc[1, ["limit_exempt_basis", "limit_exempt"]] = ["unknown", "bad"]
    reference["paused"] = reference.paused.astype(object)
    reference.loc[2, "paused"] = None
    with pytest.raises(CausalReferenceValidationError) as error:
        _prepare(reference, execution)
    assert error.value.summary["reason_counts"] == {"missing_basis": 1, "unknown_basis": 1}
    assert error.value.summary["validation_stage"] == "limit_exempt_basis"
    with pytest.raises(CausalReferenceValidationError) as error:
        _prepare(reference.iloc[:-1], execution)
    assert error.value.summary["reason_counts"] == {"missing_reference": 1}
    assert error.value.summary["execution_rows"] == 6


def test_missing_boolean_and_valid_blocked_or_exempt_rows_keep_denominator():
    execution, reference, _, _ = _inputs()
    with pytest.raises(CausalReferenceValidationError) as error:
        _prepare(reference.drop(columns="limit_exempt"), execution)
    assert error.value.summary["reason_counts"] == {"invalid_boolean": 6}
    reference.loc[0, ["paused", "has_bar"]] = [True, False]
    reference.loc[0, ["open_raw", "high_limit", "low_limit"]] = None
    reference.loc[1, ["limit_exempt", "limit_exempt_basis"]] = [True, "vendor_sentinel"]
    reference.loc[1, ["high_limit", "low_limit"]] = None
    reference.attrs["execution_reference"] = {"availability": {"market_open_verified": True}}
    _, manifest = _prepare(reference, execution)
    assert manifest["limit_basis_validation"]["eligible_rows"] == 6
    assert manifest["limit_basis_validation"]["reason_counting"] == (
        "one primary reason per execution row"
    )
    assert manifest["timing"]["availability_verified"] is False
