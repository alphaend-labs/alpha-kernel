"""Exercise capacity artifacts through the actual evaluation pipeline."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pandas as pd
import pytest

from model_bench.core.config_spec import PlotsSection
from model_bench.evaluation.pipeline import run_eval_pipeline


@pytest.mark.parametrize("backend", ["pandas", "numpy"])
def test_pipeline_writes_capacity_data_and_plot(tmp_path, backend):
    dates = pd.date_range("2024-01-01", periods=6)
    panel = pd.DataFrame(
        [
            {
                "datetime": day,
                "instrument": inst,
                "open": price,
                "close": price,
                "amount": 100000.0,
                "volume": 1000.0,
            }
            for day in dates
            for inst, price in [("AAA", 10.0), ("BBB", 20.0)]
        ]
    )
    predictions = panel.loc[panel.datetime.isin(dates[1:-2]), ["datetime", "instrument"]].copy()
    predictions["pred"] = predictions.instrument.map({"AAA": 1.0, "BBB": 0.0})
    predictions["target"] = predictions["pred"] * 0.01
    predictions["split"] = "test"
    predictions["horizon"] = "1d"
    predictions["model_name"] = "fixture"
    predictions["run_id"] = "impact"
    panel_path = tmp_path / "panel.parquet"
    prediction_path = tmp_path / "predictions.parquet"
    panel.to_parquet(panel_path)
    predictions.to_parquet(prediction_path)
    paths = SimpleNamespace(
        predictions_dir=tmp_path,
        metrics_dir=tmp_path / "metrics",
        figures_dir=tmp_path / "figures",
        manifests_dir=tmp_path / "manifests",
    )
    for path in [paths.metrics_dir, paths.figures_dir, paths.manifests_dir]:
        path.mkdir()
    plots = {
        "enabled": True,
        "save_error_plot": False,
        "save_rankic_curve": False,
        "save_layered_backtest": False,
        "save_impact_cost_sensitivity": True,
    }
    PlotsSection(**plots)
    config = {
        "eval": {
            "enabled": True,
            "load_feature_panel": True,
            "feature_panel_path": str(panel_path),
            "prediction_splits": ["test"],
            "prediction_paths": {"test": str(prediction_path)},
            "plots": plots,
            "backtest": {
                "enabled": True,
                "engine": "portfolio_v1",
                "layers": 2,
                "construction": {"top_k": 1},
                "execution": {
                    "execution_backend": backend,
                    "impact_model": "sqrt",
                    "adv_window": 1,
                    "impact_coefficient": 0.01,
                },
                "account": {"initial_cash": 10000.0},
                "capacity": {"multipliers": [0.1, 0.5]},
            },
        }
    }
    ctx = SimpleNamespace(config=config, paths=paths, logger=logging.getLogger(__name__))
    summary = run_eval_pipeline(ctx)
    assert summary["capacity"]["split"] == "test"
    data = pd.read_parquet(paths.metrics_dir / "capital_sensitivity.parquet")
    assert len(data) == 2
    assert (data.total_cost > data.impact_cost).all()
    assert (data.net_return < 0).all()
    saved = json.loads((paths.metrics_dir / "capacity_summary.json").read_text())
    assert "accounting_profile" not in saved["execution"]
    assert saved["data_status"] == "complete"
    assert saved["capacity_status"] in {"constrained", "unconstrained"}
    assert saved["no_adv_diagnostics"]["blocked_order_count"] == 0
    assert summary["diagnostic_metrics"]["test"]["top_no_adv_blocked_order_count"] == 0.0
    assert summary["diagnostic_metrics"]["test"]["top_no_adv_blocked_day_count"] == 0.0
    assert summary["diagnostic_metrics"]["test"]["top_no_adv_blocked_instrument_count"] == 0.0
    png = paths.figures_dir / "impact_cost_sensitivity.png"
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_pipeline_rejects_insufficient_adv_warmup(tmp_path):
    dates = pd.date_range("2024-01-01", periods=4)
    panel = pd.DataFrame(
        [
            {
                "datetime": day,
                "instrument": inst,
                "open": price,
                "close": price,
                "amount": 100000.0,
                "volume": 1000.0,
            }
            for day in dates
            for inst, price in [("AAA", 10.0), ("BBB", 20.0)]
        ]
    )
    predictions = panel.loc[panel.datetime.isin(dates[1:-1]), ["datetime", "instrument"]].copy()
    predictions["pred"] = predictions.instrument.map({"AAA": 1.0, "BBB": 0.0})
    predictions["target"] = predictions["pred"] * 0.01
    predictions["split"] = "test"
    predictions["horizon"] = "1d"
    predictions["model_name"] = "fixture"
    predictions["run_id"] = "impact"
    panel_path = tmp_path / "panel.parquet"
    pred_path = tmp_path / "pred.parquet"
    panel.to_parquet(panel_path)
    predictions.to_parquet(pred_path)

    paths = SimpleNamespace(
        predictions_dir=tmp_path,
        metrics_dir=tmp_path / "metrics",
        figures_dir=tmp_path / "figures",
        manifests_dir=tmp_path / "manifests",
    )
    for p in [paths.metrics_dir, paths.figures_dir, paths.manifests_dir]:
        p.mkdir()

    config = {
        "eval": {
            "enabled": True,
            "load_feature_panel": True,
            "feature_panel_path": str(panel_path),
            "prediction_splits": ["test"],
            "prediction_paths": {"test": str(pred_path)},
            "backtest": {
                "enabled": True,
                "engine": "portfolio_v1",
                "construction": {"top_k": 1},
                "execution": {
                    "impact_model": "sqrt",
                    "adv_window": 5,  # Requires 5 warmup days, but only 2 available
                },
            },
        }
    }
    ctx = SimpleNamespace(config=config, paths=paths, logger=logging.getLogger(__name__))
    with pytest.raises(ValueError, match="ADV warmup validation failed"):
        run_eval_pipeline(ctx)


def test_pipeline_rejects_missing_instrument_day_in_warmup(tmp_path):
    dates = pd.date_range("2024-01-01", periods=4)
    rows = []
    for day in dates:
        rows.append(
            {
                "datetime": day,
                "instrument": "AAA",
                "open": 10.0,
                "close": 10.0,
                "amount": 100000.0,
                "volume": 1000.0,
            }
        )
        # BBB is missing on dates[0] (2024-01-01), which is the warmup day
        if day != dates[0]:
            rows.append(
                {
                    "datetime": day,
                    "instrument": "BBB",
                    "open": 20.0,
                    "close": 20.0,
                    "amount": 100000.0,
                    "volume": 1000.0,
                }
            )
    panel = pd.DataFrame(rows)
    predictions = panel.loc[panel.datetime.isin(dates[1:-1]), ["datetime", "instrument"]].copy()
    predictions["pred"] = predictions.instrument.map({"AAA": 1.0, "BBB": 0.0})
    predictions["target"] = predictions["pred"] * 0.01
    predictions["split"] = "test"
    predictions["horizon"] = "1d"
    predictions["model_name"] = "fixture"
    predictions["run_id"] = "impact"
    panel_path = tmp_path / "panel.parquet"
    pred_path = tmp_path / "pred.parquet"
    panel.to_parquet(panel_path)
    predictions.to_parquet(pred_path)

    paths = SimpleNamespace(
        predictions_dir=tmp_path,
        metrics_dir=tmp_path / "metrics",
        figures_dir=tmp_path / "figures",
        manifests_dir=tmp_path / "manifests",
    )
    for p in [paths.metrics_dir, paths.figures_dir, paths.manifests_dir]:
        p.mkdir()

    config = {
        "eval": {
            "enabled": True,
            "load_feature_panel": True,
            "feature_panel_path": str(panel_path),
            "prediction_splits": ["test"],
            "prediction_paths": {"test": str(pred_path)},
            "backtest": {
                "enabled": True,
                "engine": "portfolio_v1",
                "construction": {"top_k": 1},
                "execution": {
                    "impact_model": "sqrt",
                    "adv_window": 2,
                },
            },
        }
    }
    ctx = SimpleNamespace(config=config, paths=paths, logger=logging.getLogger(__name__))
    with pytest.raises(ValueError, match="instrument 'BBB' missing valid trading data"):
        run_eval_pipeline(ctx)


def test_pipeline_disabled_impact_skips_warmup_check(tmp_path):
    dates = pd.date_range("2024-01-01", periods=4)
    panel = pd.DataFrame(
        [
            {
                "datetime": day,
                "instrument": inst,
                "open": price,
                "close": price,
                "amount": 100000.0,
                "volume": 1000.0,
            }
            for day in dates
            for inst, price in [("AAA", 10.0), ("BBB", 20.0)]
        ]
    )
    predictions = panel.loc[panel.datetime.isin(dates[1:-1]), ["datetime", "instrument"]].copy()
    predictions["pred"] = predictions.instrument.map({"AAA": 1.0, "BBB": 0.0})
    predictions["target"] = predictions["pred"] * 0.01
    predictions["split"] = "test"
    predictions["horizon"] = "1d"
    predictions["model_name"] = "fixture"
    predictions["run_id"] = "impact"
    panel_path = tmp_path / "panel.parquet"
    pred_path = tmp_path / "pred.parquet"
    panel.to_parquet(panel_path)
    predictions.to_parquet(pred_path)

    paths = SimpleNamespace(
        predictions_dir=tmp_path,
        metrics_dir=tmp_path / "metrics",
        figures_dir=tmp_path / "figures",
        manifests_dir=tmp_path / "manifests",
    )
    for p in [paths.metrics_dir, paths.figures_dir, paths.manifests_dir]:
        p.mkdir()

    config = {
        "eval": {
            "enabled": True,
            "load_feature_panel": True,
            "feature_panel_path": str(panel_path),
            "prediction_splits": ["test"],
            "prediction_paths": {"test": str(pred_path)},
            "backtest": {
                "enabled": True,
                "engine": "portfolio_v1",
                "construction": {"top_k": 1},
                "execution": {
                    "impact_model": "disabled",
                    "adv_window": 20,
                },
            },
        }
    }
    ctx = SimpleNamespace(config=config, paths=paths, logger=logging.getLogger(__name__))
    summary = run_eval_pipeline(ctx)
    assert summary["diagnostic_metrics"]["test"]["top_no_adv_blocked_order_count"] == 0.0
