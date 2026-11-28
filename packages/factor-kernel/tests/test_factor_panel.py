from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from factor_kernel.data import factor_panel as fp
from factor_kernel.data.factor_library import load_factor_definitions, sync_public_factor_bundle
from factor_kernel.data.factor_panel import build_factor_panel


def _minimal_factor_panel_config(tmp_path: Path, factor_set: str) -> dict[str, object]:
    return {
        "data": {
            "provider_uri": str(tmp_path / "qlib"),
            "market": "csi300",
            "start_time": "2024-01-01",
            "end_time": "2024-01-31",
        },
        "factor_library": {"root_dir": str(tmp_path / "factor_library")},
        "factor_panel": {"factor_set": factor_set},
        "outputs": {
            "feature_panel_path": str(tmp_path / "features" / "panel.parquet"),
            "feature_mapping_path": str(tmp_path / "features" / "mapping.json"),
        },
    }


def test_build_factor_panel_from_library(tmp_path: Path, monkeypatch) -> None:
    library_root = tmp_path / "factor_library"
    factors_path = library_root / "public" / "alpha158" / "factors.json"
    factors_path.parent.mkdir(parents=True)
    factors_path.write_text(
        """{
  "bundle_id": "qlib.alpha158",
  "factor_set": "alpha158",
  "factors": [
    {"factor_id": "alpha158_001", "qlib_name": "KMID", "expression": "($close-$open)/$open", "index": 1},
    {"factor_id": "alpha158_002", "qlib_name": "KLEN", "expression": "($high-$low)/$open", "index": 2}
  ]
}""",
        encoding="utf-8",
    )

    config = {
        "data": {
            "provider_uri": str(tmp_path / "qlib"),
            "market": "csi300",
            "start_time": "2024-01-01",
            "end_time": "2024-01-31",
            "freq": "day",
            "region": "cn",
        },
        "factor_library": {"root_dir": str(library_root)},
        "factor_panel": {
            "factor_set": "alpha158",
            "rename_style": "auto",
        },
        "outputs": {
            "feature_panel_path": str(tmp_path / "features" / "panel.parquet"),
            "feature_mapping_path": str(tmp_path / "features" / "mapping.json"),
        },
    }

    def _fake_compute(factors, **kwargs):
        panel = pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02", "2024-01-02"]),
                "instrument": ["SH600000", "SZ000001"],
                "alpha158_001": [0.1, 0.2],
                "alpha158_002": [0.3, 0.4],
            }
        )
        library_cols = ["alpha158_001", "alpha158_002"]
        qlib_mapping = {"KMID": "alpha158_001", "KLEN": "alpha158_002"}
        return panel, library_cols, qlib_mapping

    monkeypatch.setattr(
        "factor_kernel.data.factor_panel.compute_public_factor_panel",
        _fake_compute,
    )

    summary = build_factor_panel(config=config, market="csi300")
    panel = pd.read_parquet(summary["feature_panel_path"])
    assert list(panel.columns) == ["datetime", "instrument", "alpha_001", "alpha_002"]
    assert summary["panel_shape"] == [2, 4]


def test_build_factor_panel_rejects_missing_factor_sets(tmp_path: Path) -> None:
    config = {
        "data": {
            "provider_uri": str(tmp_path / "qlib"),
            "market": "csi300",
            "start_time": "2024-01-01",
            "end_time": "2024-01-31",
        },
        "factor_library": {"root_dir": str(tmp_path / "factor_library")},
        "factor_panel": {},
        "outputs": {
            "feature_panel_path": str(tmp_path / "features" / "panel.parquet"),
            "feature_mapping_path": str(tmp_path / "features" / "mapping.json"),
        },
    }

    with pytest.raises(ValueError, match="No factor sets selected"):
        build_factor_panel(config=config)


def test_rename_output_columns_validates_prefix_and_style() -> None:
    with pytest.raises(ValueError, match="requires factor_panel.column_prefix"):
        fp._rename_output_columns(
            ["alpha158_001"],
            {"KMID": "alpha158_001"},
            factor_set="alpha158",
            panel_cfg={"rename_style": "prefix"},
        )

    with pytest.raises(ValueError, match="Unsupported factor_panel.rename_style"):
        fp._rename_output_columns(
            ["alpha158_001"],
            {"KMID": "alpha158_001"},
            factor_set="alpha158",
            panel_cfg={"rename_style": "bad"},
        )

    output_cols, mapping = fp._rename_output_columns(
        ["alpha158_001", "alpha158_002"],
        {"KMID": "alpha158_001", "KLEN": "alpha158_002"},
        factor_set="alpha158",
        panel_cfg={"rename_style": "prefix", "column_prefix": "demo"},
    )

    assert output_cols == ["demo_001", "demo_002"]
    assert mapping == {"KMID": "demo_001", "KLEN": "demo_002"}


def test_partial_canonical_panels_keep_library_factor_ids() -> None:
    output_cols, mapping = fp._rename_output_columns(
        ["wq101_001", "wq101_056"],
        {"WQAlpha1": "wq101_001", "WQAlpha56": "wq101_056"},
        factor_set="wq101",
        panel_cfg={},
        panel_status="partial",
    )

    assert output_cols == ["wq101_001", "wq101_056"]
    assert mapping == {"WQAlpha1": "wq101_001", "WQAlpha56": "wq101_056"}


def test_build_factor_panel_points_dolphindb_format_sets_to_canonical_qlib_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load(library_root, factor_set):
        return [], {
            "factor_set": factor_set,
            "expression_lang": "dolphindb",
            "module_name": "wq101alpha",
        }

    monkeypatch.setattr(fp, "load_factor_definitions", fake_load)

    with pytest.raises(NotImplementedError, match="canonical-to-qlib path") as exc_info:
        build_factor_panel(config=_minimal_factor_panel_config(tmp_path, "wq101"))

    message = str(exc_info.value)
    assert "DolphinDB-format" in message
    assert "translate_to_qlib_expression" in message
    assert "Python/DolphinDB adapter" not in message


def test_build_factor_panel_rejects_expression_language_metadata_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load(library_root, factor_set):
        return [], {
            "factor_set": factor_set,
            "expression_language": "dolphindb",
            "module_name": "custom_ddb",
        }

    monkeypatch.setattr(fp, "load_factor_definitions", fake_load)

    with pytest.raises(NotImplementedError, match="DolphinDB-format"):
        build_factor_panel(config=_minimal_factor_panel_config(tmp_path, "custom"))


def test_build_factor_panel_keeps_talib_on_python_backend_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load(library_root, factor_set):
        return [], {"factor_set": factor_set, "expression_lang": "talib"}

    monkeypatch.setattr(fp, "load_factor_definitions", fake_load)

    with pytest.raises(NotImplementedError, match="Python TA-Lib backend") as exc_info:
        build_factor_panel(config=_minimal_factor_panel_config(tmp_path, "talib"))

    assert "canonical-to-qlib path" in str(exc_info.value)


def test_build_factor_panel_reports_merge_row_loss_and_supports_outer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load(library_root, factor_set):
        return [
            {
                "factor_id": f"{factor_set}_001",
                "qlib_name": f"{factor_set.upper()}1",
                "expression": "$close",
            }
        ], {"factor_set": factor_set, "expression_lang": "qlib"}

    def fake_compute(factors, **kwargs):
        factor_id = factors[0]["factor_id"]
        if factor_id.startswith("alpha158"):
            dates = ["2024-01-02", "2024-01-03"]
            instruments = ["SH600000", "SH600001"]
            values = [1.0, 2.0]
        else:
            dates = ["2024-01-02", "2024-01-04"]
            instruments = ["SH600000", "SH600002"]
            values = [3.0, 4.0]
        panel = pd.DataFrame(
            {
                "datetime": pd.to_datetime(dates),
                "instrument": instruments,
                factor_id: values,
            }
        )
        return panel, [factor_id], {factors[0]["qlib_name"]: factor_id}

    monkeypatch.setattr(fp, "load_factor_definitions", fake_load)
    monkeypatch.setattr(fp, "compute_public_factor_panel", fake_compute)

    config = _minimal_factor_panel_config(tmp_path, "alpha158")
    config["factor_panel"] = {
        "factor_sets": ["alpha158", "alpha360"],
        "rename_style": "library",
    }

    inner_summary = build_factor_panel(config=config)

    assert inner_summary["merge_how"] == "inner"
    assert inner_summary["panel_shape"] == [1, 4]
    assert inner_summary["merge_stats"][1] == {
        "factor_set": "alpha360",
        "merge_how": "inner",
        "left_rows": 2,
        "right_rows": 2,
        "left_only_rows": 1,
        "right_only_rows": 1,
        "dropped_left_rows": 1,
        "dropped_right_rows": 1,
        "dropped_left_ratio": 0.5,
        "dropped_right_ratio": 0.5,
        "output_rows": 1,
    }

    outer_config = _minimal_factor_panel_config(tmp_path, "alpha158")
    outer_config["factor_panel"] = {
        "factor_sets": ["alpha158", "alpha360"],
        "rename_style": "library",
        "merge_how": "outer",
    }
    outer_config["outputs"] = {
        "feature_panel_path": str(tmp_path / "features" / "outer.parquet"),
        "feature_mapping_path": str(tmp_path / "features" / "outer_mapping.json"),
    }

    outer_summary = build_factor_panel(config=outer_config)

    assert outer_summary["merge_how"] == "outer"
    assert outer_summary["panel_shape"] == [3, 4]
    assert outer_summary["merge_stats"][1]["left_only_rows"] == 1
    assert outer_summary["merge_stats"][1]["right_only_rows"] == 1
    assert outer_summary["merge_stats"][1]["dropped_left_rows"] == 0
    assert outer_summary["merge_stats"][1]["dropped_right_rows"] == 0


def test_build_factor_panel_rejects_invalid_merge_how(tmp_path: Path) -> None:
    config = _minimal_factor_panel_config(tmp_path, "alpha158")
    config["factor_panel"] = {"factor_set": "alpha158", "merge_how": "left"}

    with pytest.raises(ValueError, match="factor_panel.merge_how"):
        build_factor_panel(config=config)


def test_compute_canonical_factor_panel_keeps_executable_subset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factors = [
        {
            "factor_id": "wq101_001",
            "factor_name": "wq101_001",
            "canonical_expression": "$close",
            "metadata": {"wq_name": "WQAlpha1"},
        },
        {
            "factor_id": "wq101_002",
            "factor_name": "WQAlpha2",
            "canonical_expression": "BAD($close)",
        },
        {
            "factor_id": "wq101_003",
            "factor_name": "WQAlpha3",
            "metadata": {"implemented": False},
        },
    ]

    def fake_evaluate(specs, run_spec, **kwargs):
        results = []
        for spec in specs:
            if spec.factor_id == "wq101_001":
                panel = pd.DataFrame(
                    {
                        "datetime": pd.to_datetime(["2024-01-02"]),
                        "instrument": ["SH600000"],
                        "factor_value": [1.0],
                    }
                )
                results.append(SimpleNamespace(spec=spec, status="success", panel=panel))
            else:
                results.append(
                    SimpleNamespace(
                        spec=spec,
                        status="unknown_operator",
                        panel=None,
                        error="BAD is not registered",
                    )
                )
        return SimpleNamespace(results=results)

    monkeypatch.setattr("factor_kernel.data.factor_panel.evaluate_factor_batch", fake_evaluate)

    result = fp.compute_canonical_factor_panel(
        factors,
        factor_set="wq101",
        meta={"source_profile": None},
        provider_uri=str(tmp_path / "qlib"),
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-31",
        freq="day",
        region="cn",
        panel_cfg={},
        return_diagnostics=True,
    )

    panel, library_cols, mapping, diagnostics = result
    assert library_cols == ["wq101_001"]
    assert mapping == {"WQAlpha1": "wq101_001"}
    assert panel["wq101_001"].tolist() == [1.0]
    assert diagnostics["panel_status"] == "partial"
    assert diagnostics["blocked_factors"] == [
        {"factor_id": "wq101_003", "reason_code": "source_unimplemented"}
    ]
    assert diagnostics["failed_factors"][0]["factor_id"] == "wq101_002"


def test_compute_canonical_factor_panel_rejects_all_nan_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factors = [
        {
            "factor_id": "gtja191_075",
            "factor_name": "gtjaAlpha75",
            # Any Qlib-routed field whose provider response is all NaN.
            "canonical_expression": "$vwap",
        },
        {
            "factor_id": "gtja191_001",
            "factor_name": "gtjaAlpha1",
            "canonical_expression": "$close",
        },
    ]

    def fake_evaluate(specs, run_spec, **kwargs):
        return SimpleNamespace(
            results=[
                SimpleNamespace(
                    spec=specs[0],
                    status="success",
                    panel=pd.DataFrame(
                        {
                            "datetime": pd.to_datetime(["2024-01-02"]),
                            "instrument": ["SH600000"],
                            "factor_value": [float("nan")],
                        }
                    ),
                ),
                SimpleNamespace(
                    spec=specs[1],
                    status="success",
                    panel=pd.DataFrame(
                        {
                            "datetime": pd.to_datetime(["2024-01-02"]),
                            "instrument": ["SH600000"],
                            "factor_value": [1.0],
                        }
                    ),
                ),
            ]
        )

    monkeypatch.setattr("factor_kernel.data.factor_panel.evaluate_factor_batch", fake_evaluate)
    _, library_cols, _, diagnostics = fp.compute_canonical_factor_panel(
        factors,
        factor_set="gtja191",
        meta={"source_profile": "gtja191_dolphindb_v1"},
        provider_uri=str(tmp_path / "qlib"),
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-31",
        freq="day",
        region="cn",
        panel_cfg={},
        return_diagnostics=True,
    )

    assert library_cols == ["gtja191_001"]
    assert diagnostics["panel_status"] == "partial"
    assert diagnostics["failed_factors"] == [
        {
            "factor_id": "gtja191_075",
            "reason_code": "missing_field_dependency",
            "error": "Evaluator returned an all-NaN factor panel.",
        }
    ]


def test_compute_canonical_factor_panel_skips_sync_blocked_factors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sync-time blocked factors must not reach the evaluator (internal PR #293 follow-up)."""
    factors = [
        {
            "factor_id": "gtja191_075",
            "factor_name": "gtjaAlpha75",
            "canonical_expression": "$benchmark_close",
            "execution_status": "blocked",
            "execution_reason_code": "unsupported_field",
            "execution_reason_detail": "Unregistered canonical fields: benchmark_close",
        },
        {
            "factor_id": "gtja191_001",
            "factor_name": "gtjaAlpha1",
            "canonical_expression": "$close",
            "execution_status": "ready",
            "execution_reason_code": None,
        },
    ]
    seen_specs: list = []

    def fake_evaluate(specs, run_spec, **kwargs):
        seen_specs.extend(specs)
        return SimpleNamespace(
            results=[
                SimpleNamespace(
                    spec=specs[0],
                    status="success",
                    panel=pd.DataFrame(
                        {
                            "datetime": pd.to_datetime(["2024-01-02"]),
                            "instrument": ["SH600000"],
                            "factor_value": [1.0],
                        }
                    ),
                )
            ]
        )

    monkeypatch.setattr("factor_kernel.data.factor_panel.evaluate_factor_batch", fake_evaluate)
    _, library_cols, _, diagnostics = fp.compute_canonical_factor_panel(
        factors,
        factor_set="gtja191",
        meta={"source_profile": "gtja191_dolphindb_v1"},
        provider_uri=str(tmp_path / "qlib"),
        market="csi300",
        start_time="2024-01-01",
        end_time="2024-01-31",
        freq="day",
        region="cn",
        panel_cfg={},
        return_diagnostics=True,
    )

    assert [spec.factor_id for spec in seen_specs] == ["gtja191_001"]
    assert library_cols == ["gtja191_001"]
    assert diagnostics["evaluated_num_factors"] == 1
    assert diagnostics["panel_status"] == "partial"
    assert diagnostics["blocked_factors"] == [
        {"factor_id": "gtja191_075", "reason_code": "unsupported_field"}
    ]
    assert diagnostics["failed_factors"] == []


@pytest.mark.parametrize("factor_set", ["wq101", "gtja191"])
def test_build_factor_panel_real_source_bundle_reports_partial_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    factor_set: str,
) -> None:
    library_root = tmp_path / "factor_library"
    sync_public_factor_bundle(
        factor_set=factor_set,
        config={"factor_library": {"root_dir": str(library_root)}},
    )

    def fake_evaluate(specs, run_spec, **kwargs):
        results = []
        for index, spec in enumerate(specs):
            if index == 0:
                panel = pd.DataFrame(
                    {
                        "datetime": pd.to_datetime(["2024-01-02"]),
                        "instrument": ["SH600000"],
                        "factor_value": [1.0],
                    }
                )
                results.append(SimpleNamespace(spec=spec, status="success", panel=panel))
            else:
                results.append(
                    SimpleNamespace(
                        spec=spec,
                        status="blocked",
                        panel=None,
                        error="fixture failure",
                    )
                )
        return SimpleNamespace(results=results)

    monkeypatch.setattr("factor_kernel.data.factor_panel.evaluate_factor_batch", fake_evaluate)
    config = _minimal_factor_panel_config(tmp_path, factor_set)
    config["factor_library"] = {"root_dir": str(library_root)}
    config["factor_panel"] = {"factor_set": factor_set}

    summary = build_factor_panel(config=config)

    assert summary["panel_status"] == "partial"
    # factor_panel_build_report/v1: stamped, one request list per bundle.
    written = json.loads(Path(summary["report_path"]).read_text(encoding="utf-8"))
    assert (
        written["artifact_spec"]
        == fp.FACTOR_PANEL_BUILD_REPORT_SPEC
        == ("factor_panel_build_report/v1")
    )
    assert written["bundles"][0]["external_field_requests"] == []
    assert "external_field_request" not in written["bundles"][0]
    bundle = summary["bundles"][0]
    assert bundle["requested_num_factors"] in {101, 191}
    assert bundle["evaluated_num_factors"] == 1
    assert bundle["panel_status"] == "partial"
    assert bundle["failed_factors"][0]["reason_code"] == "blocked"
    assert bundle["library_cols"] == [f"{factor_set}_001"]
    panel = pd.read_parquet(summary["feature_panel_path"])
    assert f"{factor_set}_001" in panel.columns

    factors, _ = load_factor_definitions(library_root, factor_set)
    reported_blocked = {b["factor_id"]: b["reason_code"] for b in bundle["blocked_factors"]}
    sync_blocked_ids = {
        f["factor_id"]
        for f in factors
        if f.get("execution_status") == "blocked"
        and str(f.get("canonical_expression") or "").strip()
    }
    failed_ids = {b["factor_id"] for b in bundle["failed_factors"]}
    assert sync_blocked_ids <= set(reported_blocked)
    assert not failed_ids & sync_blocked_ids
    for factor in factors:
        if factor["factor_id"] in sync_blocked_ids:
            assert reported_blocked[factor["factor_id"]] == factor["execution_reason_code"]
