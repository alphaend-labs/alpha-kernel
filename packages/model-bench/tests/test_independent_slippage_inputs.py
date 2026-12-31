"""Daily API/YAML/typed execution and persisted independent-cost audits."""

import json
import logging
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from pandas.testing import assert_frame_equal

from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    run_daily_backtest,
)
from factor_kernel.portfolio.interface import (
    build_portfolio_backtest_input,
    resolve_portfolio_v1_backtest_defaults,
    run_portfolio_backtest_e2e,
    validate_portfolio_v1_eval_requirements,
)
from model_bench.core.config import resolve_config
from model_bench.core.config_spec import validate_config
from model_bench.evaluation.pipeline import run_eval_pipeline

pytestmark = [pytest.mark.spec("SPEC-0001"), pytest.mark.spec("SPEC-0009")]


def inputs():
    dates = pd.bdate_range("2024-01-02", periods=6)
    panel = pd.DataFrame(
        [
            dict(
                datetime=d,
                instrument=inst,
                open=price,
                close=price,
                volume=1_000_000,
                amount=price * 1_000_000,
                trade_factor=1.0,
            )
            for d in dates
            for inst, price in [("AAA", 10.0), ("BBB", 20.0)]
        ]
    )
    pred = panel[panel.datetime.lt(dates[-1])][["datetime", "instrument"]].copy()
    rank = {d: n for n, d in enumerate(dates)}
    pred["pred"] = [
        float((rank[d] % 2 == 0) == (i == "AAA"))
        for d, i in zip(pred.datetime, pred.instrument, strict=True)
    ]
    pred = pred.assign(target=0.0, split="test", horizon="1d", model_name="fixture", run_id="cost")
    bench = pd.DataFrame(dict(datetime=dates, instrument="SH000300", open=100.0, close=100.0))
    return pred, panel, bench


def config(slip=10, backend="pandas"):
    return resolve_portfolio_v1_backtest_defaults(
        {
            "engine": "portfolio_v1",
            "horizon": "1d",
            "construction": {
                "method": "qlib_topk_drop",
                "top_k": 1,
                "drop_n": 1,
                "risk_degree": 0.95,
                "signal_diagnostics": {"enabled": False},
            },
            "execution": {
                "entry_price": "open",
                "missing_return_policy": "zero",
                "trade_unit": 100,
                "limit_trade_mode": "all_trades",
                "execution_backend": backend,
            },
            "costs": {
                "cost_mode": "separate_slippage",
                "commission_bps": 0,
                "slippage_bps": slip,
                "buy_cost_bps": 5,
                "sell_cost_bps": 15,
                "min_cost": 5,
            },
            "account": {"initial_cash": 100_000.0},
        }
    )


def run(cfg):
    pred, panel, bench = inputs()
    built = build_portfolio_backtest_input(
        prediction_df=pred,
        execution_panel_df=panel,
        benchmark_panel_df=bench,
        backtest_cfg=cfg,
        metric_names=None,
    )
    return run_portfolio_backtest_e2e(built)


@pytest.mark.parametrize("slip", [0, 5, 10])
@pytest.mark.parametrize("backend", ["pandas", "numpy"])
def test_api_yaml_and_typed_execution_have_identical_costs(slip, backend):
    pred, panel, bench = inputs()
    cfg = config(slip, backend)
    validate_portfolio_v1_eval_requirements(cfg, load_feature_panel=True)
    req = DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/unused", market="csi300"),
        start_time="2024-01-02",
        end_time="2024-01-09",
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1, risk_degree=0.95),
        execution=DailyExecutionSpec(
            cost_mode="separate_slippage",
            slippage_bps=slip,
            account=100_000,
            execution_backend=backend,
        ),
        backend="portfolio_v1",
    )
    public = run_daily_backtest(
        req, pred.rename(columns={"pred": "score"}), execution_panel=panel, benchmark_panel=bench
    )
    internal = run(cfg)
    assert_frame_equal(public.raw_indicator.fills, internal.fills, check_exact=True)
    assert_frame_equal(public.raw_indicator.account, internal.account, check_exact=True)
    assert public.manifest["costs"] == internal.cost_manifest
    assert public.manifest["resolved_request"]["execution"]["slippage_bps"] == slip
    assert not public.manifest["qlib_reconcilable"]


@pytest.mark.parametrize("slip", [0, 5, 10])
def test_both_marking_backends_match_every_trading_table(slip):
    left, right = run(config(slip, "pandas")), run(config(slip, "numpy"))
    for name in ("fills", "orders", "holdings", "account", "portfolio_curve", "target_weights"):
        assert_frame_equal(getattr(left, name), getattr(right, name), check_exact=True)


@pytest.mark.parametrize("slip", [0, 5, 10])
def test_account_conservation_and_cost_metrics(slip):
    result = run(config(slip))
    fills = result.fills
    actual = fills.loc[fills.fill_notional.ne(0)]
    assert len(actual) > 1
    notionals = actual.fill_notional.abs().to_numpy()
    base_rates = np.where(actual.side.eq("buy"), 0.0005, 0.0015)
    np.testing.assert_allclose(actual.commission_cost, np.maximum(notionals * base_rates, 5))
    np.testing.assert_allclose(actual.slippage_cost, notionals * slip / 10000)
    np.testing.assert_allclose(
        fills.total_cost, fills.commission_cost + fills.slippage_cost + fills.impact_cost
    )
    total_cost = fills.total_cost.sum()
    assert result.account.cash_end.iloc[-1] == pytest.approx(
        100_000 - fills.fill_notional.sum() - total_cost
    )
    assert result.account.nav_end.iloc[-1] == pytest.approx(100_000 - total_cost)
    assert result.account.trading_cost.sum() == pytest.approx(total_cost)
    assert result.account.cash_end.min() >= -1e-8
    assert result.diagnostics["top_annualized_cost_drag"] >= 0


def test_legacy_and_new_zero_additional_cost_preserve_all_trading_tables():
    cfg = config(0)
    new = run(cfg)
    cfg["costs"]["cost_mode"] = "legacy"
    old = run(cfg)
    for name in ("fills", "orders", "holdings", "account", "portfolio_curve", "target_weights"):
        assert_frame_equal(getattr(new, name), getattr(old, name), check_exact=True)


@pytest.mark.parametrize(
    "section,key",
    [
        ("costs", "slipage_bps"),
        ("costs", "impact_bps"),
        ("execution", "slippage_bps"),
        ("execution", "buy_cost_rate"),
    ],
)
def test_misplaced_or_unknown_costs_rejected_at_all_config_entrypoints(section, key):
    cfg = config()
    cfg[section][key] = 99
    for validate in (
        lambda: validate_config({"eval": {"backtest": cfg}}),
        lambda: resolve_portfolio_v1_backtest_defaults(cfg),
        lambda: validate_portfolio_v1_eval_requirements(cfg, load_feature_panel=True),
        lambda: build_portfolio_backtest_input(
            prediction_df=pd.DataFrame(),
            execution_panel_df=pd.DataFrame(),
            backtest_cfg=cfg,
            metric_names=None,
        ),
    ):
        with pytest.raises(ValueError, match="fields"):
            validate()


def test_new_mode_defaults_to_zero_slippage_without_changing_legacy_default():
    for mode, expected in [("legacy", 2), ("separate_slippage", 0)]:
        raw = {"engine": "portfolio_v1", "construction": {"top_k": 1}, "costs": {"cost_mode": mode}}
        cfg = resolve_portfolio_v1_backtest_defaults(raw)
        assert cfg["costs"]["slippage_bps"] == expected
        built = build_portfolio_backtest_input(
            prediction_df=pd.DataFrame(),
            execution_panel_df=pd.DataFrame(),
            backtest_cfg=raw,
            metric_names=None,
        )
        assert built.slippage_bps == expected


def test_wrong_engine_cannot_claim_new_mode():
    with pytest.raises(ValueError, match="only by portfolio_v1"):
        resolve_portfolio_v1_backtest_defaults(
            {"engine": "layered", "costs": {"cost_mode": "separate_slippage"}}
        )


def test_typed_endpoint_rejects_invalid_cost_mode_even_with_empty_inputs():
    pred, panel, bench = inputs()
    built = build_portfolio_backtest_input(
        prediction_df=pred,
        execution_panel_df=panel,
        benchmark_panel_df=bench,
        backtest_cfg=config(),
        metric_names=None,
    )
    with pytest.raises(ValueError, match="cost_mode"):
        run_portfolio_backtest_e2e(replace(built, cost_mode="unknown"))


def test_real_yaml_resolves_and_bad_override_fails(tmp_path):
    p = tmp_path / "cost.yaml"
    backtest = {**config(), "accounting_contract_version": 1}
    p.write_text(yaml.safe_dump({"eval": {"backtest": backtest}}))
    cfg = resolve_config(p)
    assert cfg["eval"]["backtest"]["costs"]["slippage_bps"] == 10
    with pytest.raises(ValueError, match="Misplaced"):
        resolve_config(p, overrides=["eval.backtest.execution.slippage_bps=5"])


@pytest.mark.parametrize("mode,slip", [("separate_slippage", 10), ("legacy", 0), ("legacy", None)])
def test_pipeline_persists_effective_costs_and_actual_fill_breakdown(tmp_path, mode, slip):
    pred, panel, bench = inputs()
    for name, frame in [("pred", pred), ("panel", panel), ("bench", bench)]:
        frame.to_parquet(tmp_path / f"{name}.parquet")
    paths = SimpleNamespace(
        predictions_dir=tmp_path,
        metrics_dir=tmp_path / "metrics",
        manifests_dir=tmp_path / "manifests",
        figures_dir=tmp_path / "figures",
    )
    for path in (paths.metrics_dir, paths.manifests_dir, paths.figures_dir):
        path.mkdir()
    backtest = config(0 if slip is None else slip)
    backtest["costs"]["cost_mode"] = mode
    if slip is None:
        backtest["costs"].pop("slippage_bps")
    cfg = {
        "runtime": {"config_path": str(tmp_path / "cost.yaml")},
        "eval": {
            "enabled": True,
            "load_feature_panel": True,
            "feature_panel_path": str(tmp_path / "panel.parquet"),
            "benchmark_panel_path": str(tmp_path / "bench.parquet"),
            "prediction_splits": ["test"],
            "prediction_paths": {"test": str(tmp_path / "pred.parquet")},
            "plots": {"enabled": False},
            "metrics": {"error": [], "factor": [], "backtest": ["top_turnover"]},
            "backtest": backtest,
        },
    }
    summary = run_eval_pipeline(
        SimpleNamespace(config=cfg, paths=paths, logger=logging.getLogger(__name__))
    )
    audit = json.loads((paths.metrics_dir / "test_cost_manifest.json").read_text())
    saved = json.loads((paths.manifests_dir / "eval_stage_summary.json").read_text())
    resolved = json.loads((paths.manifests_dir / "eval_resolved_config.json").read_text())
    fills = pd.read_parquet(paths.metrics_dir / "test_fills.parquet")
    assert audit == summary["costs"]["test"] == saved["costs"]["test"]
    assert audit["cost_mode"] == resolved["eval"]["backtest"]["costs"]["cost_mode"] == mode
    expected_slip = slip if mode == "separate_slippage" else 0
    assert audit["requested"]["slippage_bps"] == (2 if slip is None else slip)
    if slip is None:
        assert "slippage_bps" not in resolved["eval"]["backtest"]["costs"]
    assert audit["effective"]["buy"]["slippage_bps"] == expected_slip
    np.testing.assert_allclose(
        fills.slippage_cost, fills.fill_notional.abs() * expected_slip / 10000
    )
    np.testing.assert_allclose(
        fills.total_cost, fills.commission_cost + fills.slippage_cost + fills.impact_cost
    )


@pytest.mark.parametrize("value", [None, True, "invalid"])
def test_cost_validation_preserves_structural_errors_for_malformed_eval(value):
    from pydantic import ValidationError

    from model_bench.core.config_spec import ConfigValidationError

    with pytest.raises(ConfigValidationError, match="Config validation failed") as error:
        validate_config({"eval": value})
    assert isinstance(error.value.__cause__, ValidationError)


def test_direct_cost_resolver_normalizes_engine_and_mode():
    cfg = resolve_portfolio_v1_backtest_defaults(
        {"engine": " Portfolio_V1 ", "costs": {"cost_mode": " Separate_Slippage "}}
    )
    assert cfg["costs"]["cost_mode"] == "separate_slippage"
    assert cfg["costs"]["slippage_bps"] == 0


@pytest.mark.parametrize("scope", ["eval", "root"])
@pytest.mark.parametrize("engine", [None, "layered", "portfolio_v1"])
@pytest.mark.parametrize(
    "costs, message",
    [
        ({"slippage_bps": float("nan")}, "finite"),
        ({"slippage_bps": float("inf")}, "finite"),
        ({"slipage_bps": 5}, "Unknown"),
        ({"cost_mode": "seperate_slippage"}, "cost_mode"),
    ],
)
def test_framework_rejects_invalid_daily_costs_before_eval(tmp_path, scope, engine, costs, message):
    from model_bench.core.config_spec import ConfigValidationError

    backtest = {"costs": costs}
    if engine is not None:
        backtest["engine"] = engine
    payload = {"eval": {"backtest": backtest}} if scope == "eval" else {"backtest": backtest}
    path = tmp_path / "invalid_costs.yaml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ConfigValidationError, match=message):
        resolve_config(path)


@pytest.mark.parametrize("scope", ["eval", "root"])
@pytest.mark.parametrize("engine", [None, "layered", "unknown"])
def test_framework_rejects_new_mode_for_unsupported_or_implicit_engine(tmp_path, scope, engine):
    from model_bench.core.config_spec import ConfigValidationError

    backtest = {"costs": {"cost_mode": "separate_slippage", "slippage_bps": 0}}
    if engine is not None:
        backtest["engine"] = engine
    payload = {"eval": {"backtest": backtest}} if scope == "eval" else {"backtest": backtest}
    path = tmp_path / "unsupported_engine.yaml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ConfigValidationError, match="only by portfolio_v1"):
        resolve_config(path)


@pytest.mark.parametrize(
    "backtest",
    [
        {"execution": {"slippage_bps": 5}},
        {"min_cost": 5},
        {"engine": "layered", "costs": {"unexpected_fee": 5}},
    ],
)
def test_implicit_daily_cost_schema_rejects_misplaced_and_unknown_fees(backtest):
    from model_bench.core.config_spec import ConfigValidationError

    with pytest.raises(ConfigValidationError, match="fields"):
        validate_config({"eval": {"backtest": backtest}})


@pytest.mark.parametrize("engine", [None, "layered", "portfolio_v1"])
def test_valid_legacy_daily_costs_remain_non_mutating(engine):
    from copy import deepcopy

    backtest = {
        "costs": {"cost_mode": "legacy", "slippage_bps": 2},
        "unrelated_engine_option": True,
    }
    if engine is not None:
        backtest["engine"] = engine
    if engine == "portfolio_v1":
        backtest["accounting_contract_version"] = 1
    payload = {"eval": {"backtest": backtest}}
    original = deepcopy(payload)
    validate_config(payload)
    assert payload == original


@pytest.mark.parametrize("scope", ["eval", "root"])
@pytest.mark.parametrize("side_key", ["buy_cost_bps", "sell_cost_bps"])
@pytest.mark.parametrize("explicit_mode", [False, True])
def test_legacy_side_specific_costs_reject_explicit_slippage(
    tmp_path, scope, side_key, explicit_mode
):
    from model_bench.core.config_spec import ConfigValidationError

    costs = {"slippage_bps": 2, side_key: 5}
    if explicit_mode:
        costs["cost_mode"] = "legacy"
    backtest = {"costs": costs}
    payload = {"eval": {"backtest": backtest}} if scope == "eval" else {"backtest": backtest}
    path = tmp_path / "ambiguous_legacy_costs.yaml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ConfigValidationError, match="separate_slippage"):
        resolve_config(path)


def test_other_engine_cost_schema_remains_owned_by_that_engine():
    # An engine other than the daily ones owns its own schema; daily validation must
    # not start interpreting its options or injecting daily defaults.
    from copy import deepcopy

    payload = {
        "eval": {
            "backtest": {
                "engine": "external_engine",
                "execution": {"settlement_mode": "t0_research", "buy_priority": "pred"},
                "costs": {"commission_bps": 3, "slippage_bps": 2, "min_cost": 5},
            }
        }
    }
    original = deepcopy(payload)
    validate_config(payload)
    assert payload == original


@pytest.mark.parametrize(
    "backtest",
    [
        {"costs": {"slippage_bps": float("nan")}},
        {"engine": "layered", "costs": {"cost_mode": "separate_slippage"}},
    ],
)
def test_validate_cli_rejects_bad_costs_without_execution(tmp_path, capsys, backtest):
    from model_bench.cli import run_validate

    path = tmp_path / "cli_costs.yaml"
    path.write_text(yaml.safe_dump({"eval": {"backtest": backtest}}))
    assert run_validate([str(path)]) == 1
    output = capsys.readouterr()
    assert "0/1 configs valid." in output.out
    assert "Invalid daily cost configuration" in output.out + output.err


def test_capped_impact_remains_separate_from_slippage_and_is_audited():
    cfg = config(10)
    cfg["execution"].update(
        impact_model="sqrt", impact_coefficient=0.1, adv_window=1, impact_max_bps=7
    )
    result = run(cfg)
    fills = result.fills.loc[result.fills.fill_notional.abs().gt(0)]
    assert not fills.empty
    expected_bps = np.minimum(0.1 * np.sqrt(fills.participation_rate) * 10000, 7)
    np.testing.assert_allclose(fills.impact_bps, expected_bps)
    assert fills.impact_bps.eq(7).any()
    np.testing.assert_allclose(fills.impact_cost, fills.fill_notional.abs() * expected_bps / 10000)
    np.testing.assert_allclose(fills.slippage_cost, fills.fill_notional.abs() * 10 / 10000)
    np.testing.assert_allclose(
        fills.total_cost, fills.commission_cost + fills.slippage_cost + fills.impact_cost
    )
    assert result.cost_manifest["impact"]["max_bps"] == 7
    assert result.cost_manifest["effective"]["buy"]["slippage_bps"] == 10


@pytest.mark.spec("SPEC-0020")
@pytest.mark.parametrize("price", [0.0, -1.0])
def test_evaluation_checks_delayed_deal_price_only_in_scope(price):
    from model_bench.evaluation.evaluator import evaluate_split

    pred, panel, bench = inputs()
    cfg = {"backtest": dict(config(), enabled=True)}
    baseline = evaluate_split(pred, "test", cfg, panel, bench)
    warmup = panel.iloc[:1].assign(datetime=pd.Timestamp("2023-12-29"), open=price)
    panel = pd.concat([warmup, panel], ignore_index=True)
    actual = evaluate_split(pred, "test", cfg, panel, bench)
    assert_frame_equal(actual["account_frame"], baseline["account_frame"])
    panel.loc[panel.datetime.eq(panel.datetime.max()), "open"] = price
    with pytest.raises(ValueError, match=r"2024-01-09.*AAA.*open"):
        evaluate_split(pred, "test", cfg, panel, bench)
