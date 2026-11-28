"""The internal #427 acceptance floor: the whole loop through ``factor_kernel.api`` only.

capabilities -> validation -> batch evaluation -> metrics and backtest ->
per-factor status and digests, on synthetic public-style market data with no
Qlib provider.  This file must import nothing from ``factor_kernel`` except
``factor_kernel.api`` (guarded in ``test_public_api.py``), so it is also what
a clean-venv wheel install is checked with.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import pytest

import factor_kernel.api as fk

pytestmark = pytest.mark.spec("SPEC-0019")

_START, _END = "2024-02-01", "2024-03-29"
_HISTORY_START = "2024-01-02"
_BENCHMARK = "SH000300"


def _market() -> pd.DataFrame:
    rng = np.random.default_rng(20261121)
    dates = pd.bdate_range(_HISTORY_START, _END)
    rows = []
    for index in range(24):
        instrument = f"SH6{index:05d}"
        close = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, len(dates))))
        for date, price in zip(dates, close, strict=True):
            rows.append(
                {
                    "datetime": date,
                    "instrument": instrument,
                    "open": price * (1.0 + rng.normal(0.0, 0.004)),
                    "close": price,
                    "volume": 1e6 * (1.0 + rng.random()),
                }
            )
    return pd.DataFrame(rows)


def _run_spec() -> fk.FactorRunSpec:
    # Under observation continuity every runnable operator is computed by the
    # kernel itself; only raw field leaves reach the evaluator.
    return fk.FactorRunSpec(
        provider_uri="unused",
        market="synthetic",
        start_time=_START,
        end_time=_END,
        history_policy="instrument_observation_continuity",
        history_start_time=_HISTORY_START,
    )


_CANDIDATES = {
    "mom5": "$close / DELAY($close, 5) - 1",
    "rev_rank": "-RANK(TS_MEAN($close, 5) / $close)",
    "vol_z": "TS_ZSCORE($volume, 10)",
    "needs_industry": "INDUSTRY_NEUTRALIZE($close, $industry)",
    "unknown_op": "NOT_AN_OPERATOR($close)",
}


def _usable_operators(capabilities: dict, backend: str) -> set[str]:
    usable = set()
    for operator in capabilities["operators"]:
        verdict = operator["backends"][backend]
        if verdict["executable"] and not verdict["conditions"]:
            usable.add(operator["name"])
    return usable


def _validate(expression: str, run_spec: fk.FactorRunSpec, usable: set[str]) -> str | None:
    """Return why ``expression`` is refused, or ``None`` when it may run."""
    try:
        plan = fk.build_execution_plan(expression).resolve(run_spec)
    except Exception as exc:  # any planner failure is a refusal
        return f"plan_error:{type(exc).__name__}"
    if plan.runtime_status != "ready" or plan.numeric_backend_status not in (None, "ready"):
        return plan.runtime_reason_code or plan.numeric_backend_reason_code or "blocked"
    outside = sorted(set(plan.operators) - usable)
    if outside:
        return f"needs_conditions:{','.join(outside)}"
    return None


def test_closed_loop_through_the_public_facade() -> None:
    market = _market()
    run_spec = _run_spec()

    # 1. capabilities
    capabilities = fk.get_kernel_capabilities(run_spec=run_spec)
    assert capabilities["schema"] == fk.KERNEL_CAPABILITIES_SCHEMA
    assert fk.capabilities_fingerprint_of(capabilities) == capabilities["capabilities_fingerprint"]
    assert capabilities["registry_fingerprint"] == fk.registry_fingerprint()
    usable = _usable_operators(capabilities, run_spec.execution_backend)
    assert {"DELAY", "RANK", "TS_MEAN", "TS_ZSCORE"} <= usable
    assert "INDUSTRY_NEUTRALIZE" not in usable  # needs an external field

    # 2. validation
    refusals = {
        factor_id: _validate(expression, run_spec, usable)
        for factor_id, expression in _CANDIDATES.items()
    }
    assert refusals["mom5"] is None and refusals["rev_rank"] is None
    assert refusals["vol_z"] is None
    assert refusals["needs_industry"] == "needs_conditions:INDUSTRY_NEUTRALIZE"
    assert refusals["unknown_op"] is not None
    accepted = [factor_id for factor_id, reason in refusals.items() if reason is None]

    # 3. batch evaluation, with one factor that fails at run time
    specs = [
        fk.FactorSpec(factor_id=factor_id, factor_name=factor_id, expression=_CANDIDATES[factor_id])
        for factor_id in accepted
    ] + [fk.FactorSpec(factor_id="no_field", factor_name="no_field", expression="$vwap + 1")]
    batch = fk.evaluate_factor_batch(
        specs, run_spec, qlib_evaluator=fk.field_frame_evaluator(market)
    )
    status = {result.spec.factor_id: result.status for result in batch.results}
    assert {factor_id: status[factor_id] for factor_id in accepted} == dict.fromkeys(
        accepted, "success"
    )
    assert status["no_field"] != "success"
    assert batch.success_count == len(accepted) and batch.failure_count == 1
    report = batch.to_dict()
    assert [item["status"] for item in report["results"]] == [status[s.factor_id] for s in specs]
    panels = {r.spec.factor_id: r.panel for r in batch.results if r.status == "success"}
    for panel in panels.values():
        assert panel["datetime"].min() >= pd.Timestamp(_START)
        # History before the evaluation window fed the rolling windows.
        assert panel.loc[panel["datetime"] == panel["datetime"].min(), "factor_value"].notna().all()

    # 4a. metrics: RankIC against the repo's next-day label.  A factor value
    # dated t is known at t's close, so the earliest tradable return is
    # close(t+1) -> close(t+2): label_1d = close.shift(-2) / close.shift(-1) - 1,
    # the same definition as model_bench's add_future_return_labels with
    # trade_delay=1.  close(t+1) / close(t) - 1 would grade the factor on a
    # return it could not have traded.
    labels = market.sort_values(["instrument", "datetime"]).copy()
    by_instrument = labels.groupby("instrument")["close"]
    labels["label_1d"] = by_instrument.shift(-2) / by_instrument.shift(-1) - 1.0
    prediction, _ = fk.build_prediction_frame_from_factor(
        panels["mom5"], labels[["datetime", "instrument", "label_1d"]]
    )
    summary = fk.summarize_rankic(fk.compute_daily_rankic(prediction))
    assert math.isfinite(summary["rankic_mean"]) and math.isfinite(summary["rankic_ir"])

    # 4b. portfolio_v1 backtest on explicit panels: no Qlib provider involved
    request = fk.DailyBacktestRequest(
        market_data=fk.MarketDataSpec(provider_uri="unused", market="synthetic"),
        start_time=_START,
        end_time=_END,
        benchmark=_BENCHMARK,
        strategy=fk.TopkDropoutStrategySpec(topk=5, n_drop=1),
        execution=fk.DailyExecutionSpec(account=1e6),
        backend=fk.PORTFOLIO_V1_BACKEND,
    )
    execution_panel = market.assign(amount=market["close"] * market["volume"], trade_factor=1.0)
    benchmark_panel = (
        market.groupby("datetime", as_index=False)[["open", "close"]]
        .mean()
        .assign(instrument=_BENCHMARK)
    )
    signal = prediction.set_index(["datetime", "instrument"])["pred"]
    result = fk.run_daily_backtest(
        request, signal, execution_panel=execution_panel, benchmark_panel=benchmark_panel
    )
    assert result.manifest["execution_panel_source"] == "provided"
    assert not result.daily_report.empty
    assert math.isfinite(result.metrics["annualized_excess_return"])

    # 5. digests: the backtest identity is reproducible from the public names
    assert result.manifest["signal_hash"] == fk.score_hash(fk.scope_score_frame(signal, request))
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", capabilities["capabilities_fingerprint"])
    rerun = fk.run_daily_backtest(
        request, signal, execution_panel=execution_panel, benchmark_panel=benchmark_panel
    )
    assert rerun.manifest["signal_hash"] == result.manifest["signal_hash"]
    pd.testing.assert_frame_equal(rerun.daily_report, result.daily_report)


def test_field_frame_evaluator_refuses_qlib_routed_calls() -> None:
    # Under the default history policy TS_MEAN is delegated to Qlib, which a
    # DataFrame cannot answer: the factor fails with a reason, never silently.
    run_spec = fk.FactorRunSpec(
        provider_uri="unused", market="synthetic", start_time=_START, end_time=_END
    )
    capabilities = fk.get_kernel_capabilities(run_spec=run_spec, include_environment=False)
    ts_mean = next(op for op in capabilities["operators"] if op["name"] == "TS_MEAN")
    assert ts_mean["backends"]["pandas"]["conditions"] == [
        {"code": "requires_qlib_expression_engine"}
    ]
    batch = fk.evaluate_factor_batch(
        [fk.FactorSpec(factor_id="m", factor_name="m", expression="TS_MEAN($close, 5)")],
        run_spec,
        qlib_evaluator=fk.field_frame_evaluator(_market()),
    )
    (only,) = batch.results
    assert only.status != "success"
    assert "requires_qlib_expression_engine" in str(only.error)
