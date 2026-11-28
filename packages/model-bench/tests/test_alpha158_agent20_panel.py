from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from model_bench.data.alpha158_agent20_panel import (
    finalize_merged_panel,
    load_combined_feature_mapping,
    merge_alpha158_agent20_panels,
    run_alpha158_agent20_pipeline,
    standard_agent_cols,
    standard_alpha_cols,
    standard_feature_cols,
)
from model_bench.data.dataset import _infer_feature_cols_from_config


def _mother_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]),
            "instrument": ["SH600000", "SZ000001", "SH600000", "SZ000001"],
            "close": [10.0, 20.0, 10.5, 20.5],
            "open": [9.8, 19.8, 10.2, 20.2],
            "volume": [1000.0, 2000.0, 1100.0, 2100.0],
            "alpha_001": [0.1, 0.2, 0.3, 0.4],
            "alpha_002": [0.5, 0.6, 0.7, 0.8],
            "label_1d": [0.01, 0.02, -0.01, 0.03],
            "label_5d": [0.05, 0.06, 0.04, 0.07],
            "label_10d": [0.10, 0.11, 0.09, 0.12],
            "split": ["train", "train", "valid", "valid"],
        }
    )


def _agent_panel(agent_cols: list[str]) -> pd.DataFrame:
    data = {
        "datetime": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]),
        "instrument": ["SH600000", "SZ000001", "SH600000", "SZ000001"],
    }
    for idx, col in enumerate(agent_cols, start=1):
        data[col] = [float(idx), float(idx + 1), float(idx + 2), float(idx + 3)]
    return pd.DataFrame(data)


def _base_config(tmp_path: Path) -> dict:
    feature_dir = tmp_path / "features"
    dataset_dir = tmp_path / "datasets"
    report_dir = tmp_path / "reports"
    output_dir = tmp_path / "outputs"
    for path in [feature_dir, dataset_dir, report_dir, output_dir]:
        path.mkdir(parents=True, exist_ok=True)

    return {
        "paths": {
            "shared_data_root": str(tmp_path),
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "feature_dir": str(feature_dir),
            "dataset_dir": str(dataset_dir),
            "report_dir": str(report_dir),
            "output_dir": str(output_dir),
        },
        "data": {
            "provider_uri": str(tmp_path / "qlib"),
            "market": "csi300",
            "freq": "day",
            "start_time": "2024-01-01",
            "end_time": "2024-12-31",
            "region": "cn",
        },
        "features": {"feature_prefix": "alpha_"},
        "preprocess": {
            "enabled": True,
            "fill_missing": True,
            "winsorize": True,
            "winsorize_lower": 0.01,
            "winsorize_upper": 0.99,
            "standardize": True,
            "eps": 1.0e-12,
        },
        "labels": {
            "close_col": "close",
            "horizons": [1, 5, 10],
            "label_cols": ["label_1d", "label_5d", "label_10d"],
            "trade_delay": 1,
        },
        "dataset": {"lookback": 2, "drop_nan_window": True},
        "split": {
            "train": ["2024-01-01", "2024-01-02"],
            "valid": ["2024-01-03", "2024-01-03"],
            "test": ["2024-01-04", "2024-12-31"],
        },
        "alpha158_agent20": {
            "alpha_panel_path": str(feature_dir / "alpha158_csi300_portfolio_v1.parquet"),
            "agent_panel_path": str(feature_dir / "agent20_csi300_portfolio_v1.parquet"),
            "alpha_mapping_path": str(feature_dir / "alpha158_feature_mapping_csi300.json"),
            "agent_mapping_path": str(feature_dir / "agent20_feature_mapping_csi300.json"),
        },
        "outputs": {
            "feature_panel_path": str(feature_dir / "alpha158_agent20_csi300_portfolio_v1.parquet"),
            "feature_mapping_path": str(
                feature_dir / "alpha158_agent20_feature_mapping_csi300.json"
            ),
            "dataset_path": str(
                dataset_dir / "alpha158_agent20_csi300_lookback40_portfolio_v1.npz"
            ),
            "report_path": str(report_dir / "alpha158_agent20_data_check_report_csi300.txt"),
            "pipeline_report_path": str(
                report_dir / "alpha158_agent20_pipeline_report_csi300.json"
            ),
        },
    }


def test_standard_feature_cols_order() -> None:
    cols = standard_feature_cols()
    assert len(cols) == 178
    assert cols[:2] == ["alpha_001", "alpha_002"]
    assert cols[-2:] == ["agent_019", "agent_020"]
    assert cols == standard_alpha_cols() + standard_agent_cols()


def test_merge_preserves_universe_and_labels() -> None:
    alpha_cols = ["alpha_001", "alpha_002"]
    agent_cols = ["agent_001", "agent_002"]
    joined, stats = merge_alpha158_agent20_panels(
        _mother_panel(),
        _agent_panel(agent_cols),
        alpha_cols=alpha_cols,
        agent_cols=agent_cols,
        max_missing_ratio=1.0,
    )

    assert len(joined) == 4
    assert stats["joined_rows"] == stats["alpha_rows"]
    assert set(alpha_cols + agent_cols).issubset(joined.columns)
    assert joined["label_1d"].tolist() == _mother_panel()["label_1d"].tolist()
    assert joined["split"].tolist() == _mother_panel()["split"].tolist()


def test_merge_rejects_high_missing_ratio() -> None:
    alpha_cols = ["alpha_001", "alpha_002"]
    agent_cols = ["agent_001"]
    sparse = _agent_panel(agent_cols).iloc[[0]].copy()

    with pytest.raises(ValueError, match="missing ratio exceeds"):
        merge_alpha158_agent20_panels(
            _mother_panel(),
            sparse,
            alpha_cols=alpha_cols,
            agent_cols=agent_cols,
            max_missing_ratio=0.01,
        )


def test_finalize_merged_panel_skips_preprocess(tmp_path: Path) -> None:
    alpha_cols = ["alpha_001", "alpha_002"]
    agent_cols = ["agent_001", "agent_002"]
    feature_cols = alpha_cols + agent_cols
    joined, _ = merge_alpha158_agent20_panels(
        _mother_panel(),
        _agent_panel(agent_cols),
        alpha_cols=alpha_cols,
        agent_cols=agent_cols,
        max_missing_ratio=1.0,
    )

    panel, stats = finalize_merged_panel(joined, feature_cols, _base_config(tmp_path))

    assert stats["preprocess_skipped"] is True
    assert stats["residual_missing"] == 0
    assert set(feature_cols).issubset(panel.columns)


def test_infer_feature_cols_from_config_supports_explicit_list() -> None:
    df = pd.DataFrame(
        {
            "alpha_001": [1.0],
            "agent_001": [2.0],
            "close": [3.0],
            "datetime": pd.to_datetime(["2024-01-02"]),
            "instrument": ["SH600000"],
        }
    )
    config = {"features": {"feature_cols": ["alpha_001", "agent_001"]}}
    assert _infer_feature_cols_from_config(df, config) == ["alpha_001", "agent_001"]


def test_load_combined_feature_mapping(tmp_path: Path) -> None:
    alpha_map_path = tmp_path / "alpha.json"
    agent_map_path = tmp_path / "agent.json"
    alpha_map_path.write_text('{"alpha_001": "Alpha158 factor 1"}', encoding="utf-8")
    agent_map_path.write_text(
        '{"agent_001": {"factor_name": "Agent factor 1"}}',
        encoding="utf-8",
    )

    combined = load_combined_feature_mapping(
        alpha_map_path,
        agent_map_path,
        feature_cols=["alpha_001", "agent_001"],
    )

    assert combined["alpha_001"] == "Alpha158 factor 1"
    assert combined["agent_001"]["factor_name"] == "Agent factor 1"


def test_run_alpha158_agent20_pipeline_builds_npz(tmp_path: Path) -> None:
    config = _base_config(tmp_path)
    alpha_cols = ["alpha_001", "alpha_002"]
    agent_cols = ["agent_001", "agent_002"]
    config["features"]["feature_cols"] = alpha_cols + agent_cols
    config_path = tmp_path / "alpha158_agent20.yaml"
    import yaml

    config_path.write_text(yaml.dump(config), encoding="utf-8")

    _mother_panel().to_parquet(config["alpha158_agent20"]["alpha_panel_path"], index=False)
    _agent_panel(agent_cols).to_parquet(config["alpha158_agent20"]["agent_panel_path"], index=False)

    Path(config["alpha158_agent20"]["alpha_mapping_path"]).write_text(
        '{"alpha_001": "a1", "alpha_002": "a2"}',
        encoding="utf-8",
    )
    Path(config["alpha158_agent20"]["agent_mapping_path"]).write_text(
        '{"agent_001": "g1", "agent_002": "g2"}',
        encoding="utf-8",
    )

    summary = run_alpha158_agent20_pipeline(
        str(config_path),
        skip_npz=False,
        max_missing_ratio=1.0,
    )

    assert summary["dataset_shapes"]["X"][-1] == 4
    assert Path(summary["outputs"]["feature_panel_path"]).exists()
    assert Path(summary["dataset_path"]).exists()
