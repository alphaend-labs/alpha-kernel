import shutil
from pathlib import Path

from model_bench.cli import (
    _parse_dataset_filters,
    build_ablation_parser,
    build_dataset_parser,
    build_parser,
    run_ablation,
    run_dataset,
)


def test_build_parser_accepts_stage_and_overrides() -> None:
    parser = build_parser()

    args = parser.parse_args(
        [
            "--config",
            "configs/experiment/daily_alpha158_patchtst_1d.yaml",
            "--stage",
            "train",
            "--set",
            "train.enabled=true",
        ]
    )

    assert args.config == "configs/experiment/daily_alpha158_patchtst_1d.yaml"
    assert args.stage == "train"
    assert args.overrides == ["train.enabled=true"]


def test_ablation_parser_accepts_execute_command() -> None:
    parser = build_ablation_parser()

    args = parser.parse_args(
        [
            "execute",
            "runs/lookback/manifest.json",
            "--no-resume",
            "--fail-fast",
            "--table-metric",
            "factor_metrics.rankic_mean",
            "--comparison-tex",
            "runs/lookback/table.tex",
            "--devices",
            "cuda:1,cuda:5",
            "--max-workers",
            "2",
        ]
    )

    assert args.action == "execute"
    assert args.manifest == "runs/lookback/manifest.json"
    assert args.no_resume is True
    assert args.fail_fast is True
    assert args.table_metric == ["factor_metrics.rankic_mean"]
    assert args.comparison_tex == "runs/lookback/table.tex"
    assert args.devices == "cuda:1,cuda:5"
    assert args.max_workers == 2


def test_ablation_parser_accepts_materialize_command() -> None:
    parser = build_ablation_parser()

    args = parser.parse_args(
        [
            "materialize",
            "plans/lookback.yaml",
            "--output-dir",
            "runs/lookback",
            "--force",
        ]
    )

    assert args.action == "materialize"
    assert args.plan == "plans/lookback.yaml"
    assert args.output_dir == "runs/lookback"
    assert args.force is True


def test_run_ablation_materializes_plan(tmp_path: Path) -> None:
    shutil.copytree(Path(__file__).parents[1] / "configs", tmp_path / "configs")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        """
{
  "schema_version": "1",
  "name": "lookback",
  "base_config": "configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml",
  "dimensions": [
    {
      "name": "lookback",
      "values": [
        {"dataset.lookback": 20},
        {"dataset.lookback": 60}
      ]
    }
  ]
}
""".strip()
        + "\n",
        encoding="utf-8",
    )

    assert run_ablation(["materialize", str(plan_path), "--output-dir", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "manifest.json").exists()


def test_dataset_parser_and_filters() -> None:
    args = build_dataset_parser().parse_args(
        [
            "materialize",
            "--dataset",
            "industry_membership",
            "--root",
            "/tmp/store",
            "--filter",
            "taxonomy=sw_l1,sw_l2",
            "--replace",
        ]
    )
    assert args.action == "materialize" and args.replace is True
    assert _parse_dataset_filters(args.filter) == {"taxonomy": ["sw_l1", "sw_l2"]}
    import pytest

    with pytest.raises(ValueError, match="COLUMN=V1"):
        _parse_dataset_filters(["taxonomy"])


def test_run_dataset_materializes_and_inspects(tmp_path: Path, monkeypatch, capsys) -> None:
    """`dataset materialize` pulls through the ClickHouse connector into the store;
    `dataset inspect` reads the stamp back. The client is faked, no network."""
    import json
    from types import SimpleNamespace

    import pandas as pd

    from data_connector.connectors import clickhouse as clickhouse_connector

    class _Client:
        def query(self, query, parameters=None):
            assert parameters["filter_source"] == ["code_change"]
            return SimpleNamespace(
                result_rows=[
                    (
                        "920047.BJSE",
                        "tushare",
                        "430047.BJ",
                        pd.Timestamp("2021-11-15").date(),
                        pd.Timestamp("2025-09-30").date(),
                        "code_change",
                    )
                ]
            )

    monkeypatch.setattr(clickhouse_connector, "create_client", lambda settings: _Client())
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(
        "reference:\n  clickhouse:\n    host: ch\n    database: quant_ods\n", encoding="utf-8"
    )
    root = tmp_path / "store"
    code = run_dataset(
        [
            "materialize",
            "--config",
            str(config_path),
            "--dataset",
            "instrument_code_map",
            "--root",
            str(root),
            "--filter",
            "source=code_change",
        ]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["dataset"] == "instrument_code_map/v1" and summary["rows_total"] == 1
    assert (root / "instrument_code_map" / "v1" / "data.parquet").is_file()

    assert run_dataset(["inspect", "--dataset", "instrument_code_map", "--root", str(root)]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["artifact_spec"] == "instrument_code_map/v1"
    assert (
        inspected["provenance"][0]["source"] == "clickhouse:quant_ods.instrument_code_map_current"
    )

    assert run_dataset(["inspect", "--dataset", "daily_bar", "--root", str(root)]) == 1
