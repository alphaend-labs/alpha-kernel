import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from model_bench.core.config import resolve_config
from model_bench.data import dataset
from model_bench.data.data_check import _check_strict_label_audit
from repo_env import config_file


def test_strict_profile_has_distinct_contract_identity() -> None:
    compat = resolve_config(
        config_file("templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml")
    )
    strict = resolve_config(config_file("templates/experiment/strict_oos_flat_csi300_1d.yaml"))

    assert strict["dataset"]["profile"] == "strict_oos"
    assert strict["contract"]["comparison_group"] == "strict_oos_flat_csi300_1d"
    assert strict["contract"]["comparison_group"] != compat["contract"]["comparison_group"]
    assert strict["runtime"]["contract_digest"] != compat["runtime"]["contract_digest"]


@pytest.mark.parametrize(
    ("provider_state", "calendar_source", "fallback_reason"),
    [
        ("available", "provider", None),
        ("unset", "panel", "provider_uri_not_configured"),
    ],
)
def test_strict_calendar_provenance_in_build_and_data_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_state,
    calendar_source,
    fallback_reason,
) -> None:
    dates = pd.bdate_range("2025-01-06", periods=9)
    source = tmp_path / "source.parquet"
    pd.DataFrame(
        {
            "datetime": dates,
            "instrument": "AAA",
            "close": range(10, 19),
            "factor_001": 0.5,
        }
    ).to_parquet(source)
    provider = tmp_path / "provider"
    if provider_state == "available":
        provider.mkdir()
    calendar_calls = []

    def read_calendar(**kwargs):
        calendar_calls.append(kwargs)
        return dates[::-1]

    monkeypatch.setitem(sys.modules, "qlib", SimpleNamespace(init=lambda **_: None))
    monkeypatch.setitem(
        sys.modules, "qlib.data", SimpleNamespace(D=SimpleNamespace(calendar=read_calendar))
    )
    config = {
        "data": {
            "provider_uri": None if provider_state == "unset" else str(provider),
            "rebuild_from_feature_panel_cache": True,
            "source_feature_panel_path": str(source),
        },
        "dataset": {"profile": "strict_oos"},
        "features": {"feature_prefix": "factor_"},
        "labels": {"horizons": [1], "trade_delay": 1},
        "split": {
            "train_start": "2025-01-06",
            "train_end": "2025-01-08",
            "valid_start": "2025-01-09",
            "valid_end": "2025-01-13",
            "test_start": "2025-01-14",
            "test_end": "2025-01-16",
        },
        "outputs": {
            "feature_panel_path": str(tmp_path / "panel.parquet"),
            "feature_mapping_path": str(tmp_path / "mapping.json"),
        },
    }

    panel, _, stats = dataset.build_feature_panel(config)
    audit = stats["strict_label_audit"]
    assert audit["calendar_source"] == calendar_source
    assert audit["calendar_fallback_reason"] == fallback_reason
    assert audit["calendar_size"] == 9
    assert panel.loc[0, "label_1d"] == pytest.approx(12 / 11 - 1)

    lines = _check_strict_label_audit(
        pd.read_parquet(config["outputs"]["feature_panel_path"]), config
    )
    assert "strict_label_audit_scope: recomputed_from_saved_panel_and_compared" in lines
    assert f"strict_label_calendar_source: {calendar_source}" in lines
    assert f"strict_label_calendar_fallback_reason: {fallback_reason or 'none'}" in lines
    assert len(calendar_calls) == (2 if provider_state == "available" else 0)
    assert "strict_label_audit_status: PASS" in lines
    assert "strict_label_saved_label_mismatch_count: 0" in lines
    assert "strict_label_horizon_label_1d_panel_row_missing_count: 0" in lines
    assert "strict_label_split_train_label_1d_panel_row_missing_count: 0" in lines
    assert not any(
        line.startswith("strict_label_train_to_valid_label_1d_panel_row_missing_count:")
        for line in lines
    )
    assert not any(
        line.startswith("strict_label_split_train_panel_row_missing_count:") for line in lines
    )


def test_strict_calendar_configured_missing_path_fails(
    tmp_path: Path,
) -> None:
    panel = pd.DataFrame({"datetime": pd.to_datetime(["2025-01-06"])})
    with pytest.raises(ValueError, match="provider path does not exist"):
        dataset._resolve_strict_calendar(
            panel,
            {"provider_uri": str(tmp_path / "missing-provider")},
        )


def test_strict_data_check_fails_when_saved_labels_do_not_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dates = pd.bdate_range("2025-01-06", periods=5)
    panel = pd.DataFrame(
        {
            "datetime": dates,
            "instrument": "AAA",
            "close": range(10, 15),
            "split": ["train", "train", "valid", "valid", "test"],
        }
    )
    labeled, _, _ = dataset.add_strict_future_return_labels(
        panel,
        horizons=[1],
        trade_delay=1,
        calendar_dates=dates,
    )
    labeled.loc[0, "label_1d"] = 999.0
    monkeypatch.setattr(
        dataset,
        "_resolve_strict_calendar",
        lambda *_: (
            pd.DatetimeIndex(dates),
            {"calendar_source": "panel", "calendar_fallback_reason": "provider_uri_not_configured"},
        ),
    )
    from model_bench.data.data_check import _check_strict_label_audit

    lines = _check_strict_label_audit(
        labeled,
        {"data": {"provider_uri": None}, "labels": {"horizons": [1], "trade_delay": 1}},
    )
    assert "strict_label_audit_status: FAIL" in lines
    assert "strict_label_saved_label_mismatch_count: 1" in lines


def test_strict_calendar_provider_failure_is_not_a_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_init(**_):
        raise OSError("provider unreadable")

    monkeypatch.setitem(sys.modules, "qlib", SimpleNamespace(init=fail_init))
    monkeypatch.setitem(sys.modules, "qlib.data", SimpleNamespace(D=None))
    panel = pd.DataFrame({"datetime": pd.to_datetime(["2025-01-06"])})
    with pytest.raises(ValueError, match="could not load the provider trading calendar") as exc:
        dataset._resolve_strict_calendar(panel, {"provider_uri": str(tmp_path)})
    assert isinstance(exc.value.__cause__, OSError)
