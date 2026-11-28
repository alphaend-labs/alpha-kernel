"""Independent reference source -> public/eval execution, with persisted audits."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from data_connector.api import cached_catalog
from data_connector.catalog import get_dataset_spec
from data_connector.connectors.parquet import write_store
from factor_kernel.backtest_api import (
    DailyBacktestRequest,
    DailyExecutionSpec,
    MarketDataSpec,
    TopkDropoutStrategySpec,
    run_daily_backtest,
)
from factor_kernel.portfolio.market import prepare_execution_panel
from model_bench.data.execution_reference import (
    load_execution_reference,
    make_reference_panel_loader,
)
from model_bench.evaluation.config import resolve_eval_defaults
from model_bench.evaluation.pipeline import run_eval_pipeline

pytestmark = [pytest.mark.spec("SPEC-0008"), pytest.mark.spec("SPEC-0009")]


def _inputs():
    panel = pd.DataFrame(
        [
            {
                "datetime": day,
                "instrument": inst,
                "open": price,
                "close": price,
                "volume": 10000.0,
                "amount": 200000.0,
            }
            for day in pd.bdate_range("2024-01-02", periods=5)
            for inst, price in [("SH600000", 10.0), ("SZ000001", 20.0)]
        ]
    )
    ref = panel[["datetime", "instrument"]].assign(
        paused=False,
        has_bar=True,
        is_st=False,
        limit_exempt=False,
        limit_exempt_basis="none_unchecked",
    )
    ref["close_raw"] = panel.close
    ref["high_limit"] = panel.close * 1.1
    ref["low_limit"] = panel.close * 0.9
    ref["pre_close"] = panel.close
    ref["adj_factor"] = 1.0
    pred = panel.loc[panel.datetime < panel.datetime.max(), ["datetime", "instrument"]].copy()
    pred["pred"] = pred.instrument.map({"SH600000": 1.0, "SZ000001": 0.0})
    for col, value in {
        "target": 0.0,
        "split": "test",
        "horizon": "1d",
        "model_name": "fixture",
        "run_id": "reference",
    }.items():
        pred[col] = value
    return panel, ref, pred


def _request(panel, backend="portfolio_v1", mode="required"):
    return DailyBacktestRequest(
        market_data=MarketDataSpec(provider_uri="/unused", market="csi300"),
        start_time=str(panel.datetime.min().date()),
        end_time=str(panel.datetime.max().date()),
        benchmark="SH000300",
        strategy=TopkDropoutStrategySpec(topk=1, n_drop=1),
        execution=DailyExecutionSpec(
            reference_mode=mode,
            trade_unit=None,
            account=10000.0,
            min_cost=0.0,
            buy_cost_rate=0.0,
            sell_cost_rate=0.0,
        ),
        backend=backend,
    )


def test_file_reader_preserves_open_raw_and_raw_open_alias(tmp_path):
    panel, ref, _ = _inputs()
    path = tmp_path / "reference.parquet"
    ref.assign(raw_open=panel["open"].to_numpy()).to_parquet(path)

    loaded = load_execution_reference(panel, {"reference": {"path": str(path)}})

    assert loaded["open_raw"].tolist() == panel["open"].tolist()
    assert loaded.attrs["execution_reference"]["availability"]["open_raw"] == (
        "session_open_observation"
    )


def test_causal_open_rejects_posterior_limit_basis(tmp_path):
    panel, ref, _ = _inputs()
    ref["limit_exempt_basis"] = "bar_breach"
    ref["limit_exempt"] = True
    path = tmp_path / "reference.parquet"
    ref.to_parquet(path)
    loaded = load_execution_reference(
        panel, {"reference": {"path": str(path)}}, limit_gate_mode="causal_open"
    )
    with pytest.raises(ValueError, match="posterior_exemption"):
        prepare_execution_panel(
            panel.assign(open_raw=panel["open"]),
            reference_frame=loaded,
            reference_mode="required",
            limit_gate_mode="causal_open",
        )


def test_causal_open_rejects_old_reference_without_limit_basis(tmp_path):
    panel, ref, _ = _inputs()
    ref = ref.drop(columns=["limit_exempt_basis"])
    path = tmp_path / "reference.parquet"
    ref.to_parquet(path)
    loaded = load_execution_reference(
        panel, {"reference": {"path": str(path)}}, limit_gate_mode="causal_open"
    )
    with pytest.raises(ValueError, match="missing_basis"):
        prepare_execution_panel(
            panel.assign(open_raw=panel["open"]),
            reference_frame=loaded,
            reference_mode="required",
            limit_gate_mode="causal_open",
        )


@pytest.mark.parametrize("loaded", [False, True])
@pytest.mark.parametrize("engine", ["pandas", "numpy"])
def test_public_loader_consumes_actual_panel_scope_and_persists_identity(tmp_path, loaded, engine):
    from dataclasses import replace

    panel, ref, pred = _inputs()
    path = tmp_path / "reference.parquet"
    ref.to_parquet(path)
    request = _request(panel)
    request = replace(request, execution=replace(request.execution, execution_backend=engine))
    benchmark = panel[panel.instrument.eq("SH600000")].copy()
    loader = make_reference_panel_loader({"reference": {"path": str(path)}})
    calls = []

    def tracked(req, actual):
        calls.append(actual[["datetime", "instrument"]])
        return loader(req, actual)

    kwargs = {"reference_panel_loader": tracked, "qlib_initializer": lambda *a: None}
    if loaded:
        kwargs["execution_panel_loader"] = lambda *a: (panel, benchmark)
    else:
        kwargs.update(execution_panel=panel, benchmark_panel=benchmark)
    result = run_daily_backtest(request, pred.rename(columns={"pred": "score"}), **kwargs)
    assert_frame_equal(calls[0], panel[["datetime", "instrument"]])
    audit = result.manifest["reference"]
    assert audit["mode"] == "required"
    assert audit["matched_rows"] == len(panel)
    assert (
        audit["input_manifest"]["inputs"]["bundle"]["sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert result.manifest["qlib_reconcilable"] is False
    assert result.raw_indicator.fills.fill_notional.abs().sum() > 0


@pytest.mark.parametrize("extension", ["csv", "parquet"])
@pytest.mark.parametrize("mode", ["legacy", "optional", "required"])
def test_reference_gaps_preserve_execution_denominator(tmp_path, extension, mode):
    panel, ref, pred = _inputs()
    ref = ref.iloc[1:]
    path = tmp_path / f"reference.{extension}"
    if extension == "csv":
        ref.to_csv(path, index=False)
    else:
        ref.to_parquet(path)
    loader = make_reference_panel_loader({"reference": {"path": str(path)}})
    kwargs = dict(
        execution_panel=panel,
        benchmark_panel=panel[panel.instrument.eq("SH600000")],
        reference_panel_loader=loader,
    )
    if mode == "required":
        with pytest.raises(ValueError, match="reference coverage"):
            run_daily_backtest(
                _request(panel, mode=mode), pred.rename(columns={"pred": "score"}), **kwargs
            )
    else:
        result = run_daily_backtest(
            _request(panel, mode=mode), pred.rename(columns={"pred": "score"}), **kwargs
        )
        assert result.manifest["reference"]["missing_rows"] == 1
        assert result.manifest["reference"]["total_rows"] == len(panel)
        assert result.manifest["capability_gaps"]


def test_materialized_datasets_do_not_use_bars_to_cover_missing_status(tmp_path):
    panel, ref, _ = _inputs()
    datasets = {
        "reference_status": ref.drop(columns=["close_raw", "adj_factor"]).iloc[1:],
        "daily_bar": panel.assign(high=panel.close, low=panel.close, pre_close=panel.close),
        "adjustment_factor": ref[["datetime", "instrument", "adj_factor"]],
    }
    for name, frame in datasets.items():
        spec = get_dataset_spec(name)
        write_store(
            tmp_path / name / "v1/data.parquet",
            frame,
            spec,
            provenance=[{"batch": "frozen-unit"}],
            catalog_version=cached_catalog().catalog_version,
        )
    loaded = load_execution_reference(
        panel, {"reference": {"dataset_store": str(tmp_path), "load_instrument_code_map": False}}
    )
    assert len(loaded) == len(panel) - 1
    with pytest.raises(ValueError, match="reference coverage"):
        prepare_execution_panel(panel, reference_frame=loaded, reference_mode="required")
    audit = loaded.attrs["execution_reference"]["inputs"]
    assert audit["daily_bar"]["rows"] == len(panel)
    assert audit["reference_status"]["rows"] == len(panel) - 1
    assert audit["reference_status"]["store_metadata"]["provenance"] == [{"batch": "frozen-unit"}]


def test_legacy_reader_accepts_close_only_daily_bar_store(tmp_path):
    panel, ref, _ = _inputs()
    datasets = {
        "reference_status": ref.drop(columns=["close_raw", "adj_factor"]),
        "daily_bar": panel.drop(columns=["open"]).assign(
            high=panel.close, low=panel.close, pre_close=panel.close
        ),
        "adjustment_factor": ref[["datetime", "instrument", "adj_factor"]],
    }
    for name, frame in datasets.items():
        spec = get_dataset_spec(name)
        write_store(
            tmp_path / name / "v1/data.parquet",
            frame,
            spec,
            provenance=[{"batch": "legacy-close-only"}],
            catalog_version=cached_catalog().catalog_version,
        )

    loaded = load_execution_reference(
        panel,
        {"reference": {"dataset_store": str(tmp_path), "load_instrument_code_map": False}},
    )
    assert "close_raw" in loaded.columns
    assert "open_raw" not in loaded.columns
    assert loaded.attrs["execution_reference"]["availability"]["open_raw"] == (
        "not_requested_for_legacy_close"
    )
    with pytest.raises(ValueError, match="open_raw|limit_exempt_basis"):
        prepare_execution_panel(
            panel,
            reference_frame=loaded,
            reference_mode="required",
            limit_gate_mode="causal_open",
        )


def _pipeline(tmp_path, reference_mode="required", missing=False):
    panel, ref, pred = _inputs()
    panel.to_parquet(tmp_path / "panel.parquet")
    pred.to_parquet(tmp_path / "pred.parquet")
    if missing:
        ref = ref.iloc[1:]
    ref.to_parquet(tmp_path / "ref.parquet")
    paths = SimpleNamespace(
        predictions_dir=tmp_path,
        metrics_dir=tmp_path / "metrics",
        manifests_dir=tmp_path / "manifests",
        figures_dir=tmp_path / "figures",
    )
    for path in (paths.metrics_dir, paths.manifests_dir, paths.figures_dir):
        path.mkdir(exist_ok=True)
    cfg = {
        "runtime": {"config_path": str(tmp_path / "eval.yaml")},
        "eval": {
            "enabled": True,
            "load_feature_panel": True,
            "feature_panel_path": str(tmp_path / "panel.parquet"),
            "prediction_splits": ["test"],
            "prediction_paths": {"test": str(tmp_path / "pred.parquet")},
            "plots": {"enabled": False},
            "metrics": {"error": [], "factor": [], "backtest": ["top_turnover"]},
            "backtest": {
                "enabled": True,
                "engine": "portfolio_v1",
                "layers": 2,
                "construction": {"top_k": 1},
                "execution": {"reference_mode": reference_mode},
                "reference": {"path": "ref.parquet"},
                "account": {"initial_cash": 10000.0},
            },
        },
    }
    return SimpleNamespace(config=cfg, paths=paths, logger=logging.getLogger(__name__))


def test_real_eval_pipeline_writes_strict_manifest_and_resolves_reference_path(tmp_path):
    ctx = _pipeline(tmp_path)
    run_eval_pipeline(ctx)
    audit = json.loads((ctx.paths.metrics_dir / "test_reference_manifest.json").read_text())
    resolved = json.loads((ctx.paths.manifests_dir / "eval_resolved_config.json").read_text())
    assert audit["mode"] == "required"
    assert audit["matched_ratio"] == 1.0
    assert audit["input_manifest"]["inputs"]["bundle"]["path"] == str(tmp_path / "ref.parquet")
    assert resolved["eval"]["backtest"]["execution"]["reference_mode"] == "required"
    assert (ctx.paths.metrics_dir / "test_fills.parquet").is_file()


def test_yaml_required_reaches_engine_and_rejects_missing_row(tmp_path):
    with pytest.raises(ValueError, match="reference coverage"):
        run_eval_pipeline(_pipeline(tmp_path, missing=True))


@pytest.mark.parametrize(
    "settings",
    [
        {"price_basis": "adjusted"},
        {"path": "x", "sha256": "bad"},
        {"unknown": 1},
        {"path": "x", "dataset_store": "y"},
    ],
)
def test_invalid_source_settings_fail_before_execution(settings):
    with pytest.raises(ValueError):
        resolve_eval_defaults(
            {"eval": {"backtest": {"engine": "portfolio_v1", "reference": settings}}}
        )


def test_snapshot_identity_mismatch_and_canonical_duplicate_rejected(tmp_path):
    panel, ref, _ = _inputs()
    path = tmp_path / "ref.parquet"
    ref.to_parquet(path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_execution_reference(panel, {"reference": {"path": str(path), "sha256": "0" * 64}})
    duplicate = pd.concat([ref, ref.iloc[:1].assign(instrument="600000.SH")])
    duplicate.to_parquet(path)
    with pytest.raises(ValueError, match="duplicate canonical"):
        load_execution_reference(panel, {"reference": {"path": str(path)}})


def test_public_rejects_conflicting_sources_and_unsupported_backend():
    panel, ref, pred = _inputs()
    signal = pred.rename(columns={"pred": "score"})
    with pytest.raises(ValueError, match="not both"):
        run_daily_backtest(
            _request(panel), signal, reference_panel=ref, reference_panel_loader=lambda *a: ref
        )
    with pytest.raises(ValueError, match="does not consume reference_panel"):
        run_daily_backtest(
            _request(panel, backend="qlib_daily_v1", mode="legacy"),
            signal,
            reference_panel_loader=lambda *a: ref,
        )


@pytest.mark.parametrize("case", ["zero", "partial", "unknown", "invalid", "complete"])
@pytest.mark.parametrize("loaded", [False, True])
@pytest.mark.parametrize("backend", ["pandas", "numpy"])
@pytest.mark.parametrize("mode", ["optional", "required"])
def test_public_source_coverage_and_validity_matrix(tmp_path, case, loaded, backend, mode):
    from dataclasses import replace

    panel, ref, pred = _inputs()
    if case == "zero":
        ref = ref.iloc[:0]
    elif case == "partial":
        ref = ref.iloc[1:]
    elif case == "unknown":
        ref["has_bar"] = ref["has_bar"].astype("boolean")
        ref.loc[0, "has_bar"] = None
    elif case == "invalid":
        ref.loc[0, "high_limit"] = -1.0
    path = tmp_path / "ref.parquet"
    ref.to_parquet(path)
    loader = make_reference_panel_loader({"reference": {"path": str(path)}})
    request = _request(panel, mode=mode)
    request = replace(request, execution=replace(request.execution, execution_backend=backend))
    benchmark = panel[panel.instrument.eq("SH600000")]
    kwargs = {"reference_panel_loader": loader, "qlib_initializer": lambda *a: None}
    if loaded:
        kwargs["execution_panel_loader"] = lambda *a: (panel, benchmark)
    else:
        kwargs.update(execution_panel=panel, benchmark_panel=benchmark)
    signal = pred.rename(columns={"pred": "score"})
    if mode == "required" and case != "complete":
        with pytest.raises(
            ValueError, match="reference coverage|required field|unknown or invalid"
        ):
            run_daily_backtest(request, signal, **kwargs)
        return
    result = run_daily_backtest(request, signal, **kwargs)
    audit = result.manifest["reference"]
    assert audit["total_rows"] == len(panel)
    expected_missing = {"zero": len(panel), "partial": 1}.get(case, 0)
    assert audit["missing_rows"] == expected_missing
    assert audit["fallback_rows"] == (
        0 if case == "complete" else (len(panel) if case == "zero" else 1)
    )
    assert audit["coverage"]["has_bar"]["missing_rows"] == (
        1 if case == "unknown" else expected_missing
    )
    assert audit["coverage"]["high_limit"]["invalid_rows"] == (1 if case == "invalid" else 0)
    assert any("internal issue #333" in gap for gap in result.manifest["capability_gaps"])


def test_required_without_source_rejects_and_inline_source_remains_supported(tmp_path):
    panel, ref, pred = _inputs()
    request = _request(panel)
    signal = pred.rename(columns={"pred": "score"})
    kwargs = {"benchmark_panel": panel[panel.instrument.eq("SH600000")]}
    with pytest.raises(ValueError, match="needs a reference frame"):
        run_daily_backtest(request, signal, execution_panel=panel, **kwargs)
    inline = panel.merge(ref, on=["datetime", "instrument"], validate="one_to_one")
    result = run_daily_backtest(request, signal, execution_panel=inline, **kwargs)
    assert result.manifest["reference"]["mode"] == "required"
    assert result.manifest["reference"]["fallback_rows"] == 0


@pytest.mark.parametrize("extension", ["csv", "parquet"])
@pytest.mark.parametrize("integer_dates", [False, True])
@pytest.mark.parametrize("mode", ["optional", "required"])
def test_compact_vendor_dates_do_not_silently_lose_reference_coverage(
    tmp_path, extension, integer_dates, mode
):
    panel, ref, pred = _inputs()
    ref = ref.rename(columns={"datetime": "trade_date", "instrument": "wind_code"})
    ref["trade_date"] = ref.trade_date.dt.strftime("%Y%m%d")
    if integer_dates:
        ref["trade_date"] = ref.trade_date.astype("int64")
    path = tmp_path / f"compact.{extension}"
    if extension == "csv":
        ref.to_csv(path, index=False)
    else:
        ref.to_parquet(path)
    result = run_daily_backtest(
        _request(panel, mode=mode),
        pred.rename(columns={"pred": "score"}),
        execution_panel=panel,
        benchmark_panel=panel[panel.instrument.eq("SH600000")],
        reference_panel_loader=make_reference_panel_loader({"reference": {"path": str(path)}}),
    )
    assert result.manifest["reference"]["matched_rows"] == len(panel)
    assert result.manifest["reference"]["matched_ratio"] == 1.0
    assert result.manifest["reference"]["fallback_rows"] == 0


@pytest.mark.parametrize("invalid_date", [20240132, 1704153600000000000])
def test_invalid_numeric_reference_dates_fail_instead_of_falling_back(tmp_path, invalid_date):
    panel, ref, _ = _inputs()
    ref["datetime"] = invalid_date
    path = tmp_path / "invalid_date.parquet"
    ref.to_parquet(path)
    with pytest.raises(ValueError):
        load_execution_reference(panel, {"reference": {"path": str(path)}})


def test_official_derived_historical_events_via_independent_reader():
    fixture = Path(__file__).parent / "fixtures/official_execution_reference"
    manifest = json.loads((fixture / "manifest.json").read_text())
    panel = pd.read_csv(fixture / "official_execution_observations.csv", parse_dates=["datetime"])
    # Existing Qlib flags must not overrule independently supported daily states.
    panel["is_limit_up_flag"] = True
    panel["is_limit_down_flag"] = True
    panel["is_suspended_flag"] = True
    reference = load_execution_reference(
        panel,
        {
            "reference": {
                "path": str(fixture / "official_derived_reference.csv"),
                "sha256": manifest["files"]["official_derived_reference.csv"],
            }
        },
    )
    prepared = prepare_execution_panel(panel, reference_frame=reference, reference_mode="required")
    for case in manifest["cases"]:
        row = prepared.loc[
            prepared.instrument.eq(case["instrument"])
            & prepared.datetime.eq(pd.to_datetime(case["date"]))
        ].iloc[0]
        for field, expected in case["expected_flags"].items():
            assert bool(row[field]) == expected, (case["case_id"], field)
    audit = prepared.attrs["reference_manifest"]
    assert audit["matched_rows"] == 12
    assert audit["fallback_rows"] == 0
    assert audit["derived_flags"]["paused"] == 1
    assert audit["derived_flags"]["no_bar"] == 1
    assert audit["timing"]["availability_verified"] is False


def test_eval_inherits_global_frozen_store_and_persists_effective_source(tmp_path):
    ctx = _pipeline(tmp_path)
    panel, ref, _ = _inputs()
    store = tmp_path / "frozen-store"
    datasets = {
        "reference_status": ref.drop(columns=["close_raw", "adj_factor"]),
        "daily_bar": panel.assign(high=panel.close, low=panel.close, pre_close=panel.close),
        "adjustment_factor": ref[["datetime", "instrument", "adj_factor"]],
    }
    for name, frame in datasets.items():
        write_store(
            store / name / "v1/data.parquet",
            frame,
            get_dataset_spec(name),
            provenance=[{"batch": "inherited-store"}],
            catalog_version=cached_catalog().catalog_version,
        )
    ctx.config["reference"] = {
        "enabled": True,
        "columns": ["paused"],
        "join_daily_bar": True,
        "dataset_store": str(store),
        "clickhouse": {"host": "must-not-connect"},
        "load_instrument_code_map": False,
        "require_legacy_bse_resolved": False,
    }
    ctx.config["eval"]["backtest"]["reference"] = {}
    run_eval_pipeline(ctx)
    saved = json.loads((ctx.paths.manifests_dir / "eval_resolved_config.json").read_text())
    effective = saved["eval"]["backtest"]["reference"]
    assert effective["dataset_store"] == str(store)
    assert effective["require_legacy_bse_resolved"] is False
    assert "join_daily_bar" not in effective
    audit = json.loads((ctx.paths.metrics_dir / "test_reference_manifest.json").read_text())
    assert audit["matched_ratio"] == 1.0
    assert audit["input_manifest"]["inputs"]["reference_status"]["store_metadata"][
        "provenance"
    ] == [{"batch": "inherited-store"}]


def test_eval_explicit_pinned_file_does_not_inherit_network_mapping(tmp_path, monkeypatch):
    import model_bench.data.instrument_codes as codes

    ctx = _pipeline(tmp_path)
    ctx.config["contract"] = {"name": "pinned-file", "enforce": True}
    ctx.config["reference"] = {
        "dataset_store": "/must-not-read",
        "clickhouse": {"host": "must-not-connect"},
        "load_instrument_code_map": True,
    }
    ctx.config["eval"]["backtest"]["reference"]["sha256"] = hashlib.sha256(
        (tmp_path / "ref.parquet").read_bytes()
    ).hexdigest()

    def fail_network(*args, **kwargs):
        raise AssertionError("An explicit file attempted automatic network mapping")

    monkeypatch.setattr(codes, "fetch_instrument_code_map", fail_network)
    run_eval_pipeline(ctx)
    saved = json.loads((ctx.paths.manifests_dir / "eval_resolved_config.json").read_text())
    effective = saved["eval"]["backtest"]["reference"]
    assert effective["load_instrument_code_map"] is False
    assert not any(
        effective.get(k) for k in ["clickhouse", "dataset_store", "highfreq_config_path"]
    )


def test_reference_mapping_file_hash_is_verified_before_parsing(tmp_path):
    panel, ref, _ = _inputs()
    path = tmp_path / "reference.parquet"
    ref.to_parquet(path, index=False)
    mapping = tmp_path / "mapping.parquet"
    pd.DataFrame(
        [
            {
                "vendor": "wind",
                "vendor_code": "830799.BJ",
                "instrument": "920799.BJSE",
                "valid_from": None,
                "valid_to": "2025-10-09",
                "source": "code_change",
            }
        ]
    ).to_parquet(mapping, index=False)
    digest = hashlib.sha256(mapping.read_bytes()).hexdigest()
    cfg = {
        "reference": {
            "path": str(path),
            "instrument_code_map_path": str(mapping),
            "instrument_code_map_sha256": digest,
        }
    }
    loaded = load_execution_reference(panel, cfg)
    assert loaded.attrs["execution_reference"]["code_mapping"]["input"]["sha256"] == digest
    mapping.write_bytes(mapping.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="code map SHA-256 mismatch"):
        load_execution_reference(panel, cfg)


def test_direct_reference_loader_obeys_enforced_file_contract(tmp_path):
    panel, ref, _ = _inputs()
    path = tmp_path / "reference.parquet"
    ref.to_parquet(path, index=False)
    cfg = {"contract": {"enforce": True}, "reference": {"path": str(path)}}
    with pytest.raises(ValueError, match="sha256 is required"):
        make_reference_panel_loader(cfg)
    with pytest.raises(ValueError, match="sha256 is required"):
        load_execution_reference(panel, cfg)


@pytest.mark.parametrize("api", ["direct", "factory"])
def test_explicit_eval_reader_scope_uses_effective_source_and_freezes_loader(tmp_path, api):
    panel, ref, _ = _inputs()
    top = tmp_path / "top.parquet"
    selected = tmp_path / "eval.parquet"
    ref.assign(close_raw=1.0).to_parquet(top)
    ref.assign(close_raw=2.0).to_parquet(selected)
    config = {
        "contract": {"enforce": True},
        "reference": {"enabled": True, "path": str(top)},
        "eval": {
            "backtest": {
                "reference": {
                    "path": str(selected),
                    "sha256": hashlib.sha256(selected.read_bytes()).hexdigest(),
                }
            }
        },
    }
    if api == "direct":
        result = load_execution_reference(panel, config, reference_scope="eval")
    else:
        loader = make_reference_panel_loader(config, reference_scope="eval")
        config["eval"]["backtest"]["reference"]["path"] = str(top)
        result = loader(_request(panel), panel)
    assert result.close_raw.eq(2.0).all()
    # A default direct-reader call retains its top-level-only input contract.
    with pytest.raises(ValueError, match="Unknown backtest.reference"):
        load_execution_reference(panel, config)


@pytest.mark.parametrize("local", [None, "absent"])
def test_eval_reader_scope_requires_explicit_opt_in(local):
    config = {"reference": {"dataset_store": "/unused"}, "eval": {"backtest": {}}}
    if local is None:
        config["eval"]["backtest"]["reference"] = None
    with pytest.raises(ValueError, match="must opt in"):
        make_reference_panel_loader(config, reference_scope="eval")


@pytest.mark.parametrize("contract", ["x", [], False])
def test_direct_reader_rejects_malformed_contract_with_clear_error(contract):
    with pytest.raises(ValueError, match="contract must be a mapping"):
        make_reference_panel_loader({"contract": contract})


def test_reference_scope_never_selects_implicitly_when_both_sources_present(tmp_path):
    panel, ref, _ = _inputs()
    top = tmp_path / "top.parquet"
    local = tmp_path / "local.parquet"
    ref.assign(close_raw=1.0).to_parquet(top)
    ref.assign(close_raw=2.0).to_parquet(local)
    config = {
        "reference": {"path": str(top)},
        "eval": {"backtest": {"reference": {"path": str(local)}}},
    }
    assert load_execution_reference(panel, config).close_raw.eq(1.0).all()
    assert load_execution_reference(panel, config, reference_scope="eval").close_raw.eq(2.0).all()
    with pytest.raises(ValueError, match="reference_scope"):
        make_reference_panel_loader(config, reference_scope="automatic")


def test_store_with_automatic_mapping_does_not_open_unused_highfreq_config(tmp_path):
    panel, ref, _ = _inputs()
    store = tmp_path / "reference-store"
    datasets = {
        "reference_status": ref.drop(columns=["close_raw", "adj_factor"]),
        "daily_bar": panel.assign(high=panel.close, low=panel.close, pre_close=panel.close),
        "adjustment_factor": ref[["datetime", "instrument", "adj_factor"]],
        "instrument_code_map": pd.DataFrame(
            {
                "vendor": ["wind"],
                "vendor_code": ["600000.SH"],
                "instrument": ["600000.XSHG"],
                "valid_from": [pd.NaT],
                "valid_to": [pd.NaT],
                "source": ["code_change"],
            }
        ),
    }
    for name, frame in datasets.items():
        write_store(
            store / name / "v1/data.parquet",
            frame,
            get_dataset_spec(name),
            provenance=[{"batch": "synthetic-store-unused-connection"}],
            catalog_version=cached_catalog().catalog_version,
        )
    config = {
        "contract": {"enforce": True},
        "reference": {
            "dataset_store": str(store),
            "highfreq_config_path": str(tmp_path / "must-not-be-opened.yaml"),
        },
    }
    result = load_execution_reference(panel, config)
    assert len(result) == len(panel)
    assert result.attrs["execution_reference"]["code_mapping"]["resolver_size"] > 0


@pytest.mark.parametrize("has_open", [False, True])
@pytest.mark.parametrize("gate", ["legacy_close", "causal_open"])
@pytest.mark.parametrize("entry", ["direct", "loader"])
def test_dataset_reader_requests_only_gate_fields(tmp_path, monkeypatch, has_open, gate, entry):
    from dataclasses import replace

    import model_bench.data.execution_reference as reader

    panel, ref, _ = _inputs()
    bars = panel.assign(
        open=panel.close * 0.99, high=panel.close, low=panel.close * 0.9, pre_close=panel.close
    )
    if not has_open:
        bars = bars.drop(columns="open")
    for name, frame in {
        "reference_status": ref.drop(columns=["close_raw", "adj_factor"]),
        "daily_bar": bars,
        "adjustment_factor": ref[["datetime", "instrument", "adj_factor"]],
    }.items():
        write_store(
            tmp_path / name / "v1/data.parquet",
            frame,
            get_dataset_spec(name),
            provenance=[],
            catalog_version=cached_catalog().catalog_version,
        )
    config = {"reference": {"dataset_store": str(tmp_path), "load_instrument_code_map": False}}
    calls = []
    original = reader.load_dataset

    def observe(config, name, **kwargs):
        calls.append((name, kwargs["fields"]))
        return original(config, name, **kwargs)

    monkeypatch.setattr(reader, "load_dataset", observe)
    if entry == "direct":
        loaded = reader.load_execution_reference(panel, config, limit_gate_mode=gate)
    else:
        request = _request(panel)
        request = replace(request, execution=replace(request.execution, limit_gate_mode=gate))
        loaded = reader.make_reference_panel_loader(config)(request, panel)
    want_open = has_open and gate == "causal_open"
    assert ("open_raw" in loaded) is want_open
    assert loaded["close_raw"].tolist() == bars["close"].tolist()
    if want_open:
        assert loaded["open_raw"].tolist() == bars["open"].tolist()
    expected = ["open", "close"] if want_open else ["close"]
    assert [fields for name, fields in calls if name == "daily_bar"] == [expected]
    audit = loaded.attrs["execution_reference"]["inputs"]["daily_bar"]
    assert audit["requested_fields"] == expected
    availability = loaded.attrs["execution_reference"]["availability"]["open_raw"]
    assert availability == (
        "not_requested_for_legacy_close"
        if gate == "legacy_close"
        else "session_open_observation"
        if has_open
        else "unavailable_in_source"
    )
    if gate == "legacy_close":
        # Pre-internal-#333 reader at 1436283, canonical 10-row fixture, pandas_hash_v1.
        # Keep the expected value independent of the current digest function.
        assert audit["content_sha256"] == (
            "9eca4ccb7cf3ff2e4c4eef76b99569ac66196b09b5fe48aa5df8b4f17cd41d55"
        )
    if gate == "causal_open" and not has_open:
        with pytest.raises(ValueError, match="open_raw|limit_exempt_basis"):
            prepare_execution_panel(
                panel,
                reference_frame=loaded,
                reference_mode="required",
                limit_gate_mode=gate,
            )


@pytest.mark.parametrize("gate", ["legacy_close", "causal_open"])
def test_dataset_reader_does_not_retry_source_errors(monkeypatch, gate):
    import model_bench.data.execution_reference as reader

    panel, ref, _ = _inputs()
    calls = []

    def fail(config, name, **kwargs):
        calls.append(name)
        if name == "reference_status":
            return ref.drop(columns=["close_raw", "adj_factor"])
        raise ValueError("unrelated source failure mentions ['open']")

    monkeypatch.setattr(reader, "load_dataset", fail)
    with pytest.raises(ValueError, match="unrelated source failure"):
        reader.load_execution_reference(
            panel,
            {"reference": {"clickhouse": {"host": "unused"}, "load_instrument_code_map": False}},
            limit_gate_mode=gate,
        )
    assert calls == ["reference_status", "daily_bar"]


@pytest.mark.parametrize("gate", ["legacy_close", "causal_open"])
def test_eval_dataset_reader_uses_resolved_gate(tmp_path, gate):
    ctx = _pipeline(tmp_path)
    panel, ref, _ = _inputs()
    store = tmp_path / "store"
    for name, frame in {
        "reference_status": ref.drop(columns=["close_raw", "adj_factor"]),
        "daily_bar": panel.assign(high=panel.close, low=panel.close, pre_close=panel.close),
        "adjustment_factor": ref[["datetime", "instrument", "adj_factor"]],
    }.items():
        write_store(
            store / name / "v1/data.parquet",
            frame,
            get_dataset_spec(name),
            provenance=[],
            catalog_version=cached_catalog().catalog_version,
        )
    ctx.config["eval"]["backtest"]["reference"] = {
        "dataset_store": str(store),
        "load_instrument_code_map": False,
    }
    ctx.config["eval"]["backtest"]["execution"].update(
        limit_gate_mode=gate,
        entry_price="open",
    )
    run_eval_pipeline(ctx)
    audit = json.loads((ctx.paths.metrics_dir / "test_reference_manifest.json").read_text())
    fields = audit["input_manifest"]["inputs"]["daily_bar"]["requested_fields"]
    assert fields == (["open", "close"] if gate == "causal_open" else ["close"])
    assert audit["limit_gate_mode"] == gate
    assert audit["timing"]["availability_verified"] is False


@pytest.mark.parametrize("gate", ["legacy_close", "causal_open"])
def test_missing_daily_bar_store_preserves_connector_diagnostic(tmp_path, gate):
    from data_connector.connectors.parquet import DatasetNotMaterializedError

    panel, ref, _ = _inputs()
    write_store(
        tmp_path / "reference_status/v1/data.parquet",
        ref.drop(columns=["close_raw", "adj_factor"]),
        get_dataset_spec("reference_status"),
        provenance=[],
        catalog_version=cached_catalog().catalog_version,
    )
    with pytest.raises(
        DatasetNotMaterializedError, match="dataset materialize --dataset daily_bar"
    ):
        load_execution_reference(
            panel,
            {"reference": {"dataset_store": str(tmp_path), "load_instrument_code_map": False}},
            limit_gate_mode=gate,
        )


@pytest.mark.parametrize("gate", ["legacy_close", "causal_open"])
@pytest.mark.parametrize("backend", ["pandas", "numpy"])
def test_eval_pipeline_normalizes_gate_before_reference_loading(tmp_path, gate, backend):
    """Exercise real file loading, execution and persisted artifacts, not only e2e."""
    from copy import deepcopy

    contexts = []
    for name, spelling in (("canonical", gate), ("variant", f" {gate.upper()} ")):
        directory = tmp_path / name
        directory.mkdir()
        ctx = _pipeline(directory)
        reference_path = directory / "ref.parquet"
        reference = pd.read_parquet(reference_path)
        reference["open_raw"] = reference["close_raw"]
        reference.to_parquet(reference_path)
        ctx.config["eval"]["backtest"]["execution"].update(
            limit_gate_mode=spelling, entry_price="open", execution_backend=backend
        )
        original = deepcopy(ctx.config)
        run_eval_pipeline(ctx)
        assert ctx.config == original
        resolved = json.loads((ctx.paths.manifests_dir / "eval_resolved_config.json").read_text())
        assert resolved["eval"]["backtest"]["execution"]["limit_gate_mode"] == gate
        audit = json.loads((ctx.paths.metrics_dir / "test_reference_manifest.json").read_text())
        assert audit["limit_gate_mode"] == gate
        assert audit["matched_ratio"] == 1.0
        assert audit["timing"]["availability_verified"] is False
        contexts.append(ctx)
    canonical, variant = contexts
    for suffix in (
        "orders",
        "fills",
        "portfolio_curve",
        "daily_holdings",
        "daily_account",
        "target_weights",
    ):
        expected = pd.read_parquet(canonical.paths.metrics_dir / f"test_{suffix}.parquet")
        actual = pd.read_parquet(variant.paths.metrics_dir / f"test_{suffix}.parquet")
        assert not expected.empty, suffix
        if suffix == "fills":
            assert expected["fill_notional"].gt(0.0).any()
        assert_frame_equal(expected, actual, check_exact=True)
    for name in ("backtest_metrics.json", "eval_metrics.json"):
        assert json.loads((canonical.paths.metrics_dir / name).read_text()) == json.loads(
            (variant.paths.metrics_dir / name).read_text()
        )


@pytest.mark.parametrize("gate", ["", "   ", "unknown_gate"])
def test_eval_rejects_invalid_gate_before_reading_reference(tmp_path, monkeypatch, gate):
    from model_bench.evaluation import pipeline

    ctx = _pipeline(tmp_path)
    ctx.config["eval"]["backtest"]["execution"]["limit_gate_mode"] = gate

    def unexpected_read(*args, **kwargs):
        pytest.fail("Invalid gate reached the reference reader")

    monkeypatch.setattr(pipeline, "load_execution_reference", unexpected_read)
    with pytest.raises(ValueError, match="execution.limit_gate_mode must be"):
        run_eval_pipeline(ctx)


@pytest.mark.parametrize("execution_backend", ["pandas", "numpy"])
def test_checked_nonexempt_file_reaches_public_backtest(tmp_path, execution_backend):
    from dataclasses import replace

    panel, ref, prediction = _inputs()
    path = tmp_path / "checked-reference.parquet"
    ref.assign(open_raw=panel.open, limit_exempt_basis="none_bar_checked").to_parquet(path)
    loaded = load_execution_reference(
        panel, {"reference": {"path": str(path)}}, limit_gate_mode="causal_open"
    )
    request = _request(panel)
    request = replace(
        request,
        execution=replace(
            request.execution, limit_gate_mode="causal_open", execution_backend=execution_backend
        ),
    )
    benchmark = panel[panel.instrument.eq("SH600000")].assign(instrument="SH000300")
    result = run_daily_backtest(
        request,
        prediction.rename(columns={"pred": "score"}),
        execution_panel=panel,
        benchmark_panel=benchmark,
        reference_panel=loaded,
    )
    assert result.raw_indicator.fills.fill_amount.sum() > 0
    audit = result.manifest["reference"]
    assert audit["limit_basis_validation"]["eligible_rows"] == len(panel)
    assert not audit["timing"]["availability_verified"]
