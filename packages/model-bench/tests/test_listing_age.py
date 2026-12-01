from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model_bench.core.config_contract import LISTING_AGE_BASIS, contract_payload
from model_bench.data import listing_age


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
    ages, source = listing_age.load_listing_age(
        panel, {"provider_uri": str(tmp_path)}, "reference", config
    )
    assert source == "instrument_master"
    assert ages.tolist() == [1, 2]
    (tmp_path / "instruments").mkdir()
    (tmp_path / "instruments/all.txt").write_text("SH600026\t2024-06-28\t2024-07-02\n")
    with pytest.raises(ValueError, match="Missing listing dates"):
        listing_age.load_listing_age(panel, {"provider_uri": str(tmp_path)}, "qlib", config)


def test_reference_listing_before_calendar_has_unknown_age(tmp_path, monkeypatch):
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

    ages, _ = listing_age.load_listing_age(panel, {"provider_uri": str(tmp_path)}, "reference", {})
    assert np.isnan(ages[0])
    assert ages[1] == 1


@pytest.mark.spec("SPEC-0001")
def test_listing_age_basis_only_identifies_rebuilt_filtered_panels():
    config = {"trading_filter": {"enabled": True}}
    assert contract_payload(config)["trading_filter"]["listing_age_basis"] == LISTING_AGE_BASIS
    assert "listing_age_basis" not in config["trading_filter"]
    for extra in [
        {"trading_filter": {"enabled": True, "drop_new_listing": False}},
        {"data": {"rebuild_from_feature_panel_cache": True}},
        {"dataset": {"profile": "alphaloop_compatible"}},
    ]:
        assert "listing_age_basis" not in contract_payload({**config, **extra})["trading_filter"]
