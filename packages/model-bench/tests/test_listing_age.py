from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from model_bench.core.config import resolve_config
from model_bench.core.config_contract import (
    LISTING_AGE_BASIS,
    compute_contract_digest,
    contract_payload,
)
from model_bench.core.config_spec import ConfigValidationError
from model_bench.data import dataset, filters, listing_age

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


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
@pytest.mark.parametrize(
    "config",
    [
        "data/daily_csi300_qlib.yaml",
        "experiment/daily_alpha158_informer_1d.yaml",
    ],
)
def test_declared_listing_age_basis_keeps_the_contract_across_stages(config):
    resolved = [
        resolve_config(CONFIGS / config, stage=stage)
        for stage in ("data", "train", "eval", "pipeline")
    ]
    for cfg in resolved:
        assert not cfg["data"]["rebuild_from_feature_panel_cache"]
        assert cfg["trading_filter"]["listing_age_basis"] == LISTING_AGE_BASIS
        assert contract_payload(cfg)["trading_filter"]["listing_age_basis"] == LISTING_AGE_BASIS

    assert len({cfg["runtime"]["contract_digest"] for cfg in resolved}) == 1
    assert len({cfg["runtime"]["config_digest"] for cfg in resolved}) == 4


@pytest.mark.spec("SPEC-0001")
def test_historical_config_reopens_with_its_original_digests(tmp_path, monkeypatch):
    monkeypatch.delenv("ALPHA_KERNEL_DATA_ROOT", raising=False)
    monkeypatch.delenv("ALPHA_KERNEL_FACTOR_ROOT", raising=False)
    saved = tmp_path / "resolved_config.yaml"
    # Frozen digests from the pre-fix config resolver.
    old_digests = {
        "config_digest": "54412ea2a2359e3d8e1b6297358657b2e823e23c",
        "contract_digest": "9ed40070147b8eae978143c35f1dfea9369356cf",
    }
    saved.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "legacy_listing_age"},
                "trading_filter": {
                    "enabled": True,
                    "drop_new_listing": True,
                    "min_listed_days": 60,
                },
                "runtime": old_digests,
            }
        )
    )

    cfg = resolve_config(saved)
    assert "listing_age_basis" not in cfg["trading_filter"]
    assert {key: cfg["runtime"][key] for key in old_digests} == old_digests

    declared = resolve_config(
        saved, overrides=[f"trading_filter.listing_age_basis={LISTING_AGE_BASIS}"]
    )
    assert declared["runtime"]["contract_digest"] != old_digests["contract_digest"]


@pytest.mark.spec("SPEC-0001")
def test_cached_panel_contract_uses_the_source_pin():
    source = CONFIGS / "templates/profiles/strict_oos_flat_csi300_1d.yaml"
    cfg = resolve_config(source, stage="data")
    assert cfg["data"]["rebuild_from_feature_panel_cache"]
    assert "listing_age_basis" not in contract_payload(cfg)["trading_filter"]
    baseline = cfg["runtime"]["contract_digest"]
    for stage in ("train", "eval", "pipeline"):
        assert resolve_config(source, stage=stage)["runtime"]["contract_digest"] == baseline
    cfg["data"]["source_feature_panel_sha256"] = "f" * 64
    assert compute_contract_digest(cfg) != baseline


@pytest.mark.spec("SPEC-0001")
@pytest.mark.parametrize(
    ("profile", "filter_config", "requires_basis"),
    [
        ("default", {"enabled": True, "drop_new_listing": True}, True),
        ("default", {"enabled": True}, True),
        ("default", {"enabled": False, "drop_new_listing": True}, False),
        ("default", {"enabled": True, "drop_new_listing": False}, False),
        ("default", {"enabled": True, "listing_age_basis": LISTING_AGE_BASIS}, False),
        ("alphaloop_compatible", {"enabled": True, "drop_new_listing": True}, False),
    ],
)
def test_source_panel_requires_listing_age_basis_only_when_filtering(
    monkeypatch, profile, filter_config, requires_basis
):
    class ProviderAccess(Exception):
        pass

    def inspect_provider(**kwargs):
        raise ProviderAccess

    monkeypatch.setattr(dataset, "inspect_qlib_instrument_coverage", inspect_provider)
    config = resolve_config(CONFIGS / "data/daily_csi300_qlib.yaml", stage="data")
    config["dataset"]["profile"] = profile
    config["trading_filter"] = filter_config

    if requires_basis:
        with pytest.raises(
            ConfigValidationError, match=rf"trading_filter\.listing_age_basis.*{LISTING_AGE_BASIS}"
        ):
            dataset.build_feature_panel(config)
    else:
        with pytest.raises(ProviderAccess):
            dataset.build_feature_panel(config)


def test_unknown_listing_age_basis_is_rejected(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("trading_filter: {enabled: true, listing_age_basis: unsupported}\n")
    with pytest.raises(ConfigValidationError, match=r"trading_filter\.listing_age_basis"):
        resolve_config(config)
