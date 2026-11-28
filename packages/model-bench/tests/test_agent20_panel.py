from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from model_bench.data.agent20_panel import (
    finalize_agent20_panel,
    join_agent_to_mother,
    load_factor_definitions,
    run_agent20_pipeline,
)


def _factors_csv(tmp_path: Path) -> Path:
    """A synthetic factor library in the column layout an AlphaLoop export uses."""
    path = tmp_path / "factors.csv"
    pd.DataFrame(
        {
            "hypothesis": ["synthetic a", "synthetic b", "synthetic c"],
            "factor_name": ["Close_Mean_5D", "Volume_Rank", "Range_Mean_10D"],
            "factor_expression": [
                "TS_MEAN($close, 5)",
                "RANK($volume)",
                "TS_MEAN(($high - $low) / $close, 10)",
            ],
            "Rank IC": [0.03, 0.02, 0.01],
        }
    ).to_csv(path, index=False)
    return path


def _mother_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]),
            "instrument": ["SH600000", "SZ000001", "SH600000", "SZ000001"],
            "close": [10.0, 20.0, 10.5, 20.5],
            "open": [9.8, 19.8, 10.2, 20.2],
            "volume": [1000.0, 2000.0, 1100.0, 2100.0],
            "alpha_001": [0.1, 0.2, 0.3, 0.4],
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
        "features": {"feature_prefix": "agent_"},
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
        "outputs": {
            "feature_panel_path": str(feature_dir / "agent20_csi300_portfolio_v1.parquet"),
            "feature_mapping_path": str(feature_dir / "agent20_feature_mapping_csi300.json"),
            "dataset_path": str(dataset_dir / "agent20_csi300_lookback40_portfolio_v1.npz"),
            "report_path": str(report_dir / "agent20_data_check_report_csi300.txt"),
            "pipeline_report_path": str(report_dir / "agent20_pipeline_report_csi300.json"),
        },
    }


def test_load_factor_definitions_reads_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "factors.csv"
    csv_path.write_text(
        'factor_name,factor_expression\nFactorA,"TS_MEAN($close, 5)"\nFactorB,RANK($volume)\n',
        encoding="utf-8",
    )

    _, agent_cols, meta = load_factor_definitions(csv_path)

    assert agent_cols == ["agent_001", "agent_002"]
    assert meta["mapping"]["agent_001"]["factor_name"] == "FactorA"


def test_join_agent_to_mother_preserves_universe_and_labels(tmp_path: Path) -> None:
    _, agent_cols, _ = load_factor_definitions(_factors_csv(tmp_path))
    agent_cols = agent_cols[:2]
    joined, stats = join_agent_to_mother(
        _mother_panel(),
        _agent_panel(agent_cols),
        agent_cols,
        max_missing_ratio=1.0,
    )

    assert len(joined) == 4
    assert stats["joined_rows"] == stats["mother_rows"]
    assert joined["label_1d"].tolist() == _mother_panel()["label_1d"].tolist()
    assert joined["split"].tolist() == _mother_panel()["split"].tolist()


def test_join_rejects_duplicate_agent_keys(tmp_path: Path) -> None:
    _, agent_cols, _ = load_factor_definitions(_factors_csv(tmp_path))
    agent_cols = agent_cols[:1]
    agent = _agent_panel(agent_cols)
    agent = pd.concat([agent, agent.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate"):
        join_agent_to_mother(_mother_panel(), agent, agent_cols, max_missing_ratio=1.0)


def test_finalize_agent20_panel_drops_alpha_and_preprocesses(tmp_path: Path) -> None:
    _, agent_cols, _ = load_factor_definitions(_factors_csv(tmp_path))
    agent_cols = agent_cols[:2]
    joined, _ = join_agent_to_mother(
        _mother_panel(),
        _agent_panel(agent_cols),
        agent_cols,
        max_missing_ratio=1.0,
    )

    panel, stats = finalize_agent20_panel(joined, agent_cols, _base_config(tmp_path))

    assert "alpha_001" not in panel.columns
    assert set(agent_cols).issubset(panel.columns)
    assert stats["residual_missing"] == 0
    assert stats["residual_inf"] == 0


def test_run_agent20_pipeline_skip_qlib_builds_npz(tmp_path: Path, monkeypatch) -> None:
    factors_csv = tmp_path / "factors.csv"
    factors_csv.write_text(
        'factor_name,factor_expression\nFactorA,"TS_MEAN($close, 5)"\nFactorB,RANK($volume)\n',
        encoding="utf-8",
    )

    config = _base_config(tmp_path)
    config_path = tmp_path / "agent20.yaml"
    import yaml

    config_path.write_text(yaml.dump(config), encoding="utf-8")

    mother_path = tmp_path / "mother.parquet"
    _mother_panel().to_parquet(mother_path, index=False)

    _, agent_cols, _ = load_factor_definitions(factors_csv)
    raw_path = tmp_path / "raw_agent.parquet"
    _agent_panel(agent_cols).to_parquet(raw_path, index=False)

    summary = run_agent20_pipeline(
        str(config_path),
        factors_csv=factors_csv,
        mother_panel_path=mother_path,
        raw_agent_panel_path=raw_path,
        skip_qlib_compute=True,
        skip_npz=False,
        max_missing_ratio=1.0,
    )

    assert summary["dataset_shapes"]["X"][-1] == 2
    assert Path(summary["outputs"]["feature_panel_path"]).exists()
    assert Path(summary["dataset_path"]).exists()


def test_run_agent20_pipeline_rejects_high_missing_ratio(tmp_path: Path) -> None:
    factors_csv = tmp_path / "factors.csv"
    factors_csv.write_text(
        'factor_name,factor_expression\nFactorA,"TS_MEAN($close, 5)"\n',
        encoding="utf-8",
    )

    config = _base_config(tmp_path)
    config_path = tmp_path / "agent20.yaml"
    import yaml

    config_path.write_text(yaml.dump(config), encoding="utf-8")

    mother_path = tmp_path / "mother.parquet"
    _mother_panel().to_parquet(mother_path, index=False)

    _, agent_cols, _ = load_factor_definitions(factors_csv)
    sparse = _agent_panel(agent_cols).iloc[[0]].copy()
    raw_path = tmp_path / "raw_agent.parquet"
    sparse.to_parquet(raw_path, index=False)

    with pytest.raises(ValueError, match="missing ratio exceeds"):
        run_agent20_pipeline(
            str(config_path),
            factors_csv=factors_csv,
            mother_panel_path=mother_path,
            raw_agent_panel_path=raw_path,
            skip_qlib_compute=True,
            skip_npz=True,
            max_missing_ratio=0.01,
        )


def _captured_factors_csv(monkeypatch, config: Path, *extra: str) -> str:
    import sys

    from model_bench.data import agent20_panel

    seen = {}

    def _capture(config_path, **kwargs):
        seen.update(kwargs)
        return {"outputs": {"feature_panel_path": "-"}, "dataset_skipped": True, "report_path": "-"}

    monkeypatch.setattr(agent20_panel, "run_agent20_pipeline", _capture)
    monkeypatch.setattr(sys, "argv", ["agent20_panel", "--config", str(config), *extra])
    agent20_panel.main()
    return seen["factors_csv"]


def test_cli_resolves_config_paths_against_the_config_not_the_cwd(
    tmp_path: Path, monkeypatch
) -> None:
    # Internal #466: started from outside the repository with an absolute --config, a relative
    # factors_csv in that config must still be found next to the config.
    config_dir = tmp_path / "configs" / "data"
    config_dir.mkdir(parents=True)
    config = config_dir / "agent20.yaml"
    config.write_text(
        "agent20:\n  factors_csv: ../factors/f.csv\n  mother_panel_path: /abs/mother.parquet\n",
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    expected = (tmp_path / "configs" / "factors" / "f.csv").resolve()
    assert Path(_captured_factors_csv(monkeypatch, config)) == expected
    # An explicit --factors-csv keeps its command-line meaning: relative to the cwd.
    assert _captured_factors_csv(monkeypatch, config, "--factors-csv", "mine.csv") == "mine.csv"


def test_cli_resolves_an_inherited_path_against_the_parent_that_declares_it(
    tmp_path: Path, monkeypatch
) -> None:
    # Internal #466 review: a child kept in another directory that only extends the checked-in
    # config must still find the CSV next to the parent, not next to itself.
    parent_dir = tmp_path / "repo" / "configs" / "data"
    parent_dir.mkdir(parents=True)
    parent = parent_dir / "agent20.yaml"
    parent.write_text(
        "agent20:\n  factors_csv: ../factors/f.csv\n  mother_panel_path: /abs/mother.parquet\n",
        encoding="utf-8",
    )
    middle_dir = tmp_path / "team"
    middle_dir.mkdir()
    middle = middle_dir / "middle.yaml"
    middle.write_text(f"extends:\n  - {parent}\ndata:\n  market: csi300\n", encoding="utf-8")
    child_dir = tmp_path / "mine" / "nested"
    child_dir.mkdir(parents=True)
    child = child_dir / "child.yaml"
    child.write_text(
        "extends:\n  - ../../team/middle.yaml\nagent20:\n  max_missing_ratio: 0.1\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    expected = (tmp_path / "repo" / "configs" / "factors" / "f.csv").resolve()
    assert Path(_captured_factors_csv(monkeypatch, child)) == expected

    # A child that writes its own value anchors it on itself.
    override = child_dir / "override.yaml"
    override.write_text(
        "extends:\n  - ../../team/middle.yaml\nagent20:\n  factors_csv: own.csv\n",
        encoding="utf-8",
    )
    assert Path(_captured_factors_csv(monkeypatch, override)) == (child_dir / "own.csv").resolve()


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_cli_follows_the_merged_value_when_a_parent_clears_the_section(
    tmp_path: Path, monkeypatch
) -> None:
    # Internal #472: b.yaml declares factors_csv, but reset.yaml (a later parent of the same
    # branch) clears agent20, so the merged value comes from a.yaml and resolves next to it.
    _write(
        tmp_path / "a/a.yaml",
        "agent20:\n  factors_csv: a.csv\n  mother_panel_path: /abs/mother.parquet\n",
    )
    _write(tmp_path / "b/b.yaml", "agent20:\n  factors_csv: b.csv\n")
    _write(tmp_path / "reset/reset.yaml", "agent20: null\n")
    _write(
        tmp_path / "branch/branch.yaml",
        "extends: [../b/b.yaml, ../reset/reset.yaml]\nagent20:\n  max_missing_ratio: 0.1\n",
    )
    child = _write(tmp_path / "child/main.yaml", "extends: [../a/a.yaml, ../branch/branch.yaml]\n")
    monkeypatch.chdir(tmp_path)
    assert Path(_captured_factors_csv(monkeypatch, child)) == (tmp_path / "a/a.csv").resolve()

    # Without the reset, the later parent wins and its own directory anchors the path.
    _write(tmp_path / "branch/branch.yaml", "extends: [../b/b.yaml]\n")
    assert Path(_captured_factors_csv(monkeypatch, child)) == (tmp_path / "b/b.csv").resolve()


def test_cli_rejects_a_factors_csv_the_child_sets_to_null(tmp_path: Path, monkeypatch) -> None:
    _write(
        tmp_path / "a/a.yaml",
        "agent20:\n  factors_csv: a.csv\n  mother_panel_path: /abs/mother.parquet\n",
    )
    child = _write(
        tmp_path / "child/main.yaml", "extends: [../a/a.yaml]\nagent20:\n  factors_csv: null\n"
    )
    with pytest.raises(ValueError, match="Missing factors CSV"):
        _captured_factors_csv(monkeypatch, child)
    # The command line still supplies it, relative to the working directory.
    assert _captured_factors_csv(monkeypatch, child, "--factors-csv", "mine.csv") == "mine.csv"


def test_internal_agent20_config_names_a_csv_that_exists(tmp_path: Path, monkeypatch) -> None:
    from repo_env import CONFIG_ROOT

    config = CONFIG_ROOT / "internal/data/daily_agent20_csi300_portfolio_v1.yaml"
    if not config.is_file():
        pytest.skip("internal overlay not present")
    monkeypatch.setenv("ALPHA_KERNEL_DATA_ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert Path(_captured_factors_csv(monkeypatch, config)).is_file()
    # Also through a child elsewhere that only extends it.
    child = tmp_path / "child.yaml"
    child.write_text(f"extends:\n  - {config}\n", encoding="utf-8")
    assert Path(_captured_factors_csv(monkeypatch, child)).is_file()
