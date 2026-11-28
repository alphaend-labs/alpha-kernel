from pathlib import Path

import pytest

from model_bench.core.config import deep_merge, load_config_tree, parse_overrides
from model_bench.data.config import validate_data_config
from model_bench.training.config import resolve_train_defaults
from repo_env import CONFIG_ROOT, config_file


def test_parse_overrides_builds_nested_values() -> None:
    parsed = parse_overrides(
        [
            "runtime.seed=7",
            "train.enabled=true",
            "train.lr=1.0e-4",
        ]
    )

    assert parsed == {
        "runtime": {"seed": 7},
        "train": {"enabled": True, "lr": 1.0e-4},
    }


def test_deep_merge_keeps_unrelated_nested_keys() -> None:
    merged = deep_merge(
        {"train": {"enabled": False, "lr": 1.0e-3}, "runtime": {"seed": 42}},
        {"train": {"enabled": True}},
    )

    assert merged == {
        "train": {"enabled": True, "lr": 1.0e-3},
        "runtime": {"seed": 42},
    }


def test_resolve_train_defaults_uses_package_model_path() -> None:
    resolved = resolve_train_defaults({"train": {"model": {"name": "patchtst"}}})

    assert resolved["train"]["model"]["module_path"] == "model_bench.models.patchtst"


def test_validate_data_config_requires_reference_when_filter_source_is_reference(tmp_path) -> None:
    config = {
        "paths": {
            "shared_data_root": str(tmp_path / "shared"),
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "feature_dir": str(tmp_path / "feature"),
            "dataset_dir": str(tmp_path / "dataset"),
            "report_dir": str(tmp_path / "report"),
            "output_dir": str(tmp_path / "output"),
        },
        "data": {
            "provider_uri": str(tmp_path / "qlib"),
            "market": "csi500",
            "freq": "day",
            "start_time": "2025-01-20",
            "end_time": "2025-01-22",
            "region": "cn",
        },
        "features": {
            "input_type": "raw_kline",
        },
        "preprocess": {
            "enabled": False,
        },
        "labels": {
            "close_col": "close",
            "horizons": [1],
            "label_cols": ["label_1d"],
            "trade_delay": 1,
        },
        "dataset": {
            "lookback": 2,
            "drop_nan_window": True,
        },
        "split": {
            "method": "time",
            "train_start": "2025-01-20",
            "train_end": "2025-01-22",
            "valid_start": "2025-01-23",
            "valid_end": "2025-01-23",
            "test_start": "2025-01-24",
            "test_end": "2025-01-24",
        },
        "outputs": {
            "feature_panel_path": str(tmp_path / "panel.parquet"),
            "feature_mapping_path": str(tmp_path / "mapping.json"),
            "dataset_path": str(tmp_path / "dataset.npz"),
            "report_path": str(tmp_path / "report.txt"),
        },
        "trading_filter": {
            "enabled": True,
            "flag_source": "reference",
        },
        "reference": {
            "enabled": False,
        },
    }

    with pytest.raises(ValueError, match="reference.enabled=true"):
        validate_data_config(config)


def test_daily_csi300_config_resolves_market_outputs() -> None:
    from model_bench.data.config import load_config

    config = load_config(config_file("data/daily_csi300.yaml"))

    assert config["data"]["market"] == "csi300"
    assert config["outputs"]["feature_panel_path"].endswith("alpha158_csi300.parquet")
    assert config["outputs"]["dataset_path"].endswith("alpha158_csi300_lookback40.npz")


def test_vanilla_transformer_csi300_training_config_paths() -> None:
    from model_bench.core.config import load_config_tree

    config = load_config_tree(
        config_file("experiment/daily_alpha158_vanilla_transformer_csi300_1d.yaml")
    )

    assert config["data"]["market"] == "csi300"
    assert config["outputs"]["feature_panel_path"].endswith("alpha158_csi300_portfolio_v1.parquet")
    assert config["outputs"]["dataset_path"].endswith("alpha158_csi300_lookback40_portfolio_v1.npz")
    assert config["train"]["loss"]["name"] == "ic"
    assert config["eval"]["feature_panel_path"].endswith("alpha158_csi300_portfolio_v1.parquet")
    assert config["eval"]["backtest"]["engine"] == "portfolio_v1"


def test_agent20_vanilla_transformer_csi300_training_config_paths() -> None:
    from model_bench.core.config import load_config_tree

    # The agent factor sets are internal artifacts, so their configs live in the overlay.
    path = Path(config_file("internal/experiment/daily_agent20_vanilla_transformer_csi300_1d.yaml"))
    if not path.is_file():
        pytest.skip("internal overlay not present")
    config = load_config_tree(path)

    assert config["data"]["market"] == "csi300"
    assert config["features"]["feature_prefix"] == "agent_"
    assert config["outputs"]["feature_panel_path"].endswith("agent20_csi300_portfolio_v1.parquet")
    assert config["outputs"]["dataset_path"].endswith("agent20_csi300_lookback40_portfolio_v1.npz")
    assert config["train"]["loss"]["name"] == "ic"
    assert config["eval"]["feature_panel_path"].endswith("agent20_csi300_portfolio_v1.parquet")
    assert config["eval"]["backtest"]["engine"] == "portfolio_v1"
    assert config["experiment"]["name"] == "daily_agent20_vanilla_transformer_csi300_1d"


def test_portfolio_v1_configs_declare_accounting_contract_version() -> None:
    portfolio_configs = []
    for path in sorted(CONFIG_ROOT.rglob("*.yaml")):
        try:
            config = load_config_tree(path)
        except (OSError, ValueError):
            continue

        backtest = config.get("eval", {}).get("backtest", {})
        if backtest.get("engine") != "portfolio_v1":
            continue

        portfolio_configs.append(path)
        assert backtest["accounting_contract_version"] == 1, path
        execution = backtest.get("execution", {})
        assert "accounting_profile" not in execution, path

    assert portfolio_configs
