from __future__ import annotations

import pandas as pd
import pytest
import yaml

from model_bench.core.config import compute_config_digest, resolve_config
from model_bench.core.config_contract import (
    LISTING_AGE_BASIS,
    compute_contract_digest,
    contract_payload,
)
from model_bench.core.context import build_run_context
from model_bench.data import filters, listing_age


def test_reference_uses_instrument_master_and_daily_calendar(tmp_path, monkeypatch):
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars/day.txt").write_text("2024-06-28\n2024-07-01\n2024-07-02\n")
    config = {"reference": {"dataset_store": "store"}}
    panel = pd.DataFrame(
        {
            "instrument": ["600000.XSHG"] * 2,
            "datetime": pd.to_datetime(["2024-07-01", "2024-07-02"]),
        }
    )

    def load_dataset(request_config, name, *, instruments, fields):
        assert request_config is config
        assert (name, instruments, fields) == ("instrument_master", ["SH600000"], ["list_date"])
        return pd.DataFrame({"instrument": ["SH600000"], "list_date": ["2024-06-29"]})

    monkeypatch.setattr(listing_age, "load_dataset", load_dataset)
    ages, left_censored, source = listing_age.load_listing_age(
        panel, {"provider_uri": str(tmp_path)}, "reference", config
    )
    assert source == "instrument_master"
    assert ages.tolist() == [1, 2]
    assert left_censored.tolist() == [False, False]
    (tmp_path / "instruments").mkdir()
    (tmp_path / "instruments/all.txt").write_text("SH600026\t2024-06-28\t2024-07-02\n")
    with pytest.raises(ValueError, match="Missing listing dates"):
        listing_age.load_listing_age(panel, {"provider_uri": str(tmp_path)}, "qlib", config)


def test_reference_distinguishes_a_lower_bound_from_a_known_first_session(tmp_path, monkeypatch):
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars/day.txt").write_text("2024-07-01\n2024-07-02\n")
    panel = pd.DataFrame(
        {
            "instrument": ["SH600000", "SH600026"],
            "datetime": pd.Timestamp("2024-07-01"),
        }
    )
    dates = pd.DataFrame(
        {
            "instrument": ["SH600000", "SH600026"],
            "list_date": ["2000-01-01", "2024-07-01"],
        }
    )
    monkeypatch.setattr(listing_age, "load_dataset", lambda *args, **kwargs: dates)

    ages, left_censored, _ = listing_age.load_listing_age(
        panel, {"provider_uri": str(tmp_path)}, "reference", {}
    )
    assert ages.tolist() == [1, 1]
    assert left_censored.tolist() == [True, False]


@pytest.mark.parametrize(
    ("calendar", "listings", "panel_date", "message"),
    [
        (None, None, "2024-07-02", "trading calendar is missing"),
        ("", None, "2024-07-02", "must contain increasing daily dates"),
        ("2024-07-01\n2024-07-01\n", None, "2024-07-01", "must contain increasing daily dates"),
        ("2024-07-02\n2024-07-01\n", None, "2024-07-01", "must contain increasing daily dates"),
        ("2024-07-01\n", None, "2024-07-01", "requires Qlib's all-instrument file"),
        (
            "2024-07-01\n2024-07-02\n",
            ["2024-07-01", "2024-07-02"],
            "2024-07-02",
            "Conflicting listing dates",
        ),
        ("2024-07-01\n", ["2024-07-01"], "2024-07-02", "outside the provider"),
        ("2024-07-01\n2024-07-02\n", ["2024-07-02"], "2024-07-01", "before listing"),
    ],
)
def test_listing_age_rejects_invalid_calendar_or_listing_data(
    tmp_path, calendar, listings, panel_date, message
):
    if calendar is not None:
        (tmp_path / "calendars").mkdir()
        (tmp_path / "calendars/day.txt").write_text(calendar)
    if listings is not None:
        (tmp_path / "instruments").mkdir()
        (tmp_path / "instruments/all.txt").write_text(
            "".join(f"SH600000\t{date}\t2024-07-31\n" for date in listings)
        )
    panel = pd.DataFrame({"instrument": ["SH600000"], "datetime": pd.to_datetime([panel_date])})

    with pytest.raises(ValueError, match=message):
        listing_age.load_listing_age(panel, {"provider_uri": str(tmp_path)}, "qlib", None)


def test_listing_age_requires_provider_uri():
    with pytest.raises(ValueError, match=r"requires data\.provider_uri"):
        listing_age.load_listing_age(pd.DataFrame(), {}, "qlib", None)


@pytest.mark.parametrize("source", ["qlib", "reference"])
def test_left_censored_filter_requires_sixty_observable_sessions(tmp_path, monkeypatch, source):
    calendar = pd.bdate_range("2024-07-01", periods=60)
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars/day.txt").write_text("\n".join(calendar.strftime("%Y-%m-%d")) + "\n")
    if source == "qlib":
        (tmp_path / "instruments").mkdir()
        (tmp_path / "instruments/all.txt").write_text(
            f"SH600000\t{calendar[0].date()}\t{calendar[-1].date()}\n"
        )
    else:
        listings = pd.DataFrame({"instrument": ["SH600000"], "list_date": ["2024-06-28"]})
        monkeypatch.setattr(listing_age, "load_dataset", lambda *args, **kwargs: listings)

    def flags(*, work_df, **kwargs):
        return work_df[["datetime", "instrument"]], {"flag_source": source}

    monkeypatch.setattr(filters, "_resolve_tradability_flags", flags)
    options = {
        "enabled": True,
        "drop_st": False,
        "drop_suspended": False,
        "drop_limit_up_down": False,
        "min_listed_days": 60,
    }
    panel = pd.DataFrame(
        {"instrument": ["SH600000", "SH600000"], "datetime": calendar[-2:], "close": [1.0, 1.0]}
    )
    data = {"provider_uri": str(tmp_path)}
    with pytest.raises(
        ValueError, match=r"cannot establish min_listed_days=60.*observed_sessions.*59"
    ):
        filters.apply_trading_filters(panel, data, options)

    kept, stats = filters.apply_trading_filters(panel.iloc[-1:], data, options)
    assert kept["datetime"].tolist() == [calendar[-1]]
    assert stats["reason_counts"]["drop_new_listing"] == 0
    assert stats["field_stats"]["listing_age"]["left_censored_rows"] == 1


@pytest.mark.spec("SPEC-0001")
def test_listing_age_basis_is_recorded_and_preserved_by_resolved_configs(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("experiment: {name: sample}\ntrading_filter: {enabled: true}\n")
    fresh = resolve_config(config)
    assert fresh["runtime"]["listing_age_basis"] == LISTING_AGE_BASIS
    assert contract_payload(fresh)["trading_filter"]["listing_age_basis"] == LISTING_AGE_BASIS
    assert "listing_age_basis" not in fresh["trading_filter"]

    saved = tmp_path / "resolved_config.yaml"
    saved.write_text(yaml.safe_dump(fresh))
    reread = resolve_config(saved)
    assert reread["runtime"]["config_digest"] == fresh["runtime"]["config_digest"]
    assert reread["runtime"]["contract_digest"] == fresh["runtime"]["contract_digest"]

    cache = resolve_config(
        saved,
        stage="data",
        overrides=["data.rebuild_from_feature_panel_cache=true", f"artifacts.root_dir={tmp_path}"],
    )
    cache_ctx = build_run_context(cache)
    cache_snapshot = yaml.safe_load(cache_ctx.paths.resolved_config_yaml.read_text())
    assert "listing_age_basis" not in cache_snapshot["runtime"]
    assert "listing_age_basis" not in contract_payload(cache_snapshot)["trading_filter"]
    assert cache_snapshot["runtime"]["contract_digest"] == compute_contract_digest(cache_snapshot)

    fresh["runtime"].pop("listing_age_basis")
    fresh["runtime"]["config_digest"] = compute_config_digest(fresh)
    fresh["runtime"]["contract_digest"] = compute_contract_digest(fresh)
    saved.write_text(yaml.safe_dump(fresh))
    historical = resolve_config(saved)
    assert "listing_age_basis" not in historical["runtime"]
    assert historical["runtime"]["config_digest"] == fresh["runtime"]["config_digest"]
    assert historical["runtime"]["contract_digest"] == fresh["runtime"]["contract_digest"]

    rebuilt = resolve_config(saved, stage="data", overrides=[f"artifacts.root_dir={tmp_path}"])
    ctx = build_run_context(rebuilt)
    snapshot = yaml.safe_load(ctx.paths.resolved_config_yaml.read_text())
    assert snapshot["runtime"]["listing_age_basis"] == LISTING_AGE_BASIS
    assert snapshot["runtime"]["contract_digest"] != fresh["runtime"]["contract_digest"]
    assert snapshot["runtime"]["contract_digest"] == compute_contract_digest(snapshot)
    assert ctx.config_digest == compute_config_digest(snapshot)


@pytest.mark.parametrize(
    "overrides",
    [
        ["trading_filter.enabled=false"],
        ["trading_filter.drop_new_listing=false"],
        ["data.rebuild_from_feature_panel_cache=true"],
        ["dataset.profile=alphaloop_compatible"],
        ["runtime.stage=train"],
    ],
)
def test_listing_age_basis_only_identifies_rebuilt_filtered_panels(tmp_path, overrides):
    config = tmp_path / "config.yaml"
    config.write_text("trading_filter: {enabled: true}\n")
    resolved = resolve_config(config, overrides=overrides)
    assert "listing_age_basis" not in resolved["runtime"]
    assert "listing_age_basis" not in contract_payload(resolved)["trading_filter"]
