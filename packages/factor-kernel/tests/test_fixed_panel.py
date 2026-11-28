from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors import (
    FixedPanel,
    build_fixed_panel_from_qlib,
    build_standard_masks,
    fixed_panel_from_long,
    fixed_panel_to_long,
)
from factor_kernel.factors.panel import ObservedPanelValue


def test_fixed_panel_from_long_builds_complete_grid() -> None:
    panel = fixed_panel_from_long(
        pd.DataFrame(
            [
                {"datetime": "2024-01-02", "instrument": "BBB", "open": 2.0, "close": 2.2},
                {"datetime": "2024-01-02", "instrument": "AAA", "open": 1.0, "close": 1.1},
                {"datetime": "2024-01-03", "instrument": "AAA", "open": 1.2, "close": 1.3},
            ]
        ),
        field_columns=["open", "close"],
    )

    assert panel.shape == (2, 2)
    assert panel.instruments.tolist() == ["AAA", "BBB"]
    assert panel.dates.tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    np.testing.assert_allclose(panel.field("open"), [[1.0, 1.2], [2.0, np.nan]])
    np.testing.assert_allclose(panel.field("close"), [[1.1, 1.3], [2.2, np.nan]])
    assert panel.mask("observation_mask").tolist() == [[True, True], [True, False]]


def test_observation_mask_distinguishes_absent_key_from_real_nan_value() -> None:
    panel = fixed_panel_from_long(
        pd.DataFrame(
            [
                {"datetime": "2024-01-02", "instrument": "AAA", "close": np.nan},
                {"datetime": "2024-01-03", "instrument": "AAA", "close": 2.0},
                {"datetime": "2024-01-02", "instrument": "BBB", "close": 3.0},
            ]
        ),
        field_columns=["close"],
    )
    assert panel.mask("observation_mask").tolist() == [[True, True], [True, False]]

    value = ObservedPanelValue(
        panel,
        np.array([[np.nan, 20.0], [30.0, np.nan]]),
    )
    out = value.to_long(value_name="value")
    assert out[["instrument", "datetime"]].to_dict("records") == [
        {"instrument": "AAA", "datetime": pd.Timestamp("2024-01-02")},
        {"instrument": "BBB", "datetime": pd.Timestamp("2024-01-02")},
        {"instrument": "AAA", "datetime": pd.Timestamp("2024-01-03")},
    ]
    assert np.isnan(out.loc[0, "value"])
    assert out.loc[1:, "value"].tolist() == [30.0, 20.0]


def test_fixed_panel_rejects_observation_mask_that_disagrees_with_source_keys() -> None:
    source = pd.DataFrame([{"datetime": "2024-01-02", "instrument": "AAA", "close": 1.0}])
    with pytest.raises(ValueError, match="observation_mask"):
        fixed_panel_from_long(
            source,
            field_columns=["close"],
            dates=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
            instruments=pd.Index(["AAA"]),
            masks={"observation_mask": np.ones((1, 2), dtype=bool)},
        )


def test_build_standard_masks_ignores_reference_keys_outside_panel_axes() -> None:
    panel = FixedPanel(
        fields={
            "open": np.array([[10.0, 11.0], [20.0, 21.0]]),
            "close": np.array([[10.5, 12.0], [19.0, 18.0]]),
        },
        dates=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
        instruments=pd.Index(["AAA", "BBB"]),
    )
    reference = pd.DataFrame(
        [
            {"datetime": "2024-01-02", "instrument": "AAA", "is_st": 0},
            {"datetime": "2024-01-03", "instrument": "AAA", "is_st": 1},
            {"datetime": "2024-01-02", "instrument": "BBB", "is_st": 1},
            {"datetime": "2024-01-03", "instrument": "BBB", "is_st": 0},
            # Reference tables can cover the full market and a longer interval.
            {"datetime": "2024-01-04", "instrument": "AAA", "is_st": 1},
            {"datetime": "2024-01-02", "instrument": "CCC", "is_st": 1},
        ]
    )

    masks = build_standard_masks(panel, reference_frame=reference)

    assert masks["st_mask"].tolist() == [[False, True], [True, False]]


def test_fixed_panel_to_long_preserves_value_alignment() -> None:
    panel = FixedPanel(
        fields={"close": np.array([[1.0, 2.0], [3.0, 4.0]])},
        dates=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
        instruments=pd.Index(["AAA", "BBB"]),
    )

    out = fixed_panel_to_long(
        panel,
        np.array([[10.0, 20.0], [30.0, np.nan]]),
        value_name="value",
        dropna=True,
    )

    assert out.to_dict("records") == [
        {"instrument": "AAA", "datetime": pd.Timestamp("2024-01-02"), "value": 10.0},
        {"instrument": "BBB", "datetime": pd.Timestamp("2024-01-02"), "value": 30.0},
        {"instrument": "AAA", "datetime": pd.Timestamp("2024-01-03"), "value": 20.0},
    ]


def test_fixed_panel_rejects_mismatched_mask_shape() -> None:
    with pytest.raises(ValueError, match="Mask 'bad'"):
        FixedPanel(
            fields={"close": np.zeros((2, 2))},
            dates=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
            instruments=pd.Index(["AAA", "BBB"]),
            masks={"bad": np.zeros((2, 1), dtype=bool)},
        )


def test_build_standard_masks_uses_reference_status_and_limits() -> None:
    panel = FixedPanel(
        fields={
            "open": np.array([[10.0, 11.0], [20.0, 21.0]]),
            "close": np.array([[10.5, 12.0], [19.0, 18.0]]),
        },
        dates=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
        instruments=pd.Index(["AAA", "BBB"]),
    )
    reference = pd.DataFrame(
        [
            {
                "datetime": "2024-01-02",
                "instrument": "AAA",
                "paused": 0,
                "is_st": 0,
                "high_limit": 10.5,
                "low_limit": 9.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "AAA",
                "paused": 0,
                "is_st": 1,
                "high_limit": 12.0,
                "low_limit": 9.5,
            },
            {
                "datetime": "2024-01-02",
                "instrument": "BBB",
                "paused": 1,
                "is_st": 0,
                "high_limit": 25.0,
                "low_limit": 19.0,
            },
            {
                "datetime": "2024-01-03",
                "instrument": "BBB",
                "paused": 0,
                "is_st": 0,
                "high_limit": 26.0,
                "low_limit": 18.0,
            },
        ]
    )

    masks = build_standard_masks(panel, reference_frame=reference)

    assert masks["valid_price_mask"].tolist() == [[True, True], [True, True]]
    assert masks["suspended_mask"].tolist() == [[False, False], [True, False]]
    assert masks["st_mask"].tolist() == [[False, True], [False, False]]
    assert masks["limit_up_mask"].tolist() == [[True, True], [False, False]]
    assert masks["limit_down_mask"].tolist() == [[False, False], [True, True]]
    assert masks["tradable_mask"].tolist() == [[True, True], [False, True]]


def test_build_fixed_panel_from_qlib_with_fake_loaders() -> None:
    index = pd.MultiIndex.from_tuples(
        [
            ("AAA", pd.Timestamp("2024-01-02")),
            ("AAA", pd.Timestamp("2024-01-03")),
            ("BBB", pd.Timestamp("2024-01-02")),
            ("BBB", pd.Timestamp("2024-01-03")),
        ],
        names=["instrument", "datetime"],
    )
    raw = pd.DataFrame(
        {
            "$open": [10.0, 11.0, 20.0, 21.0],
            "$close": [10.5, 12.0, 19.0, 18.0],
            "$volume": [100.0, 110.0, 200.0, 210.0],
        },
        index=index,
    )
    calls: dict[str, object] = {}

    def _instruments_loader(market: str) -> list[str]:
        calls["market"] = market
        return ["AAA", "BBB"]

    def _features_loader(
        instruments: list[str],
        fields: list[str],
        *,
        start_time: str,
        end_time: str,
        freq: str,
    ) -> pd.DataFrame:
        calls["instruments"] = instruments
        calls["fields"] = fields
        calls["range"] = (start_time, end_time, freq)
        return raw

    panel = build_fixed_panel_from_qlib(
        provider_uri="/tmp/qlib",
        market="csi300",
        start_time="2024-01-02",
        end_time="2024-01-03",
        fields=["open", "close", "volume", "return", "pre_close"],
        init_fn=lambda **_: None,
        instruments_loader=_instruments_loader,
        features_loader=_features_loader,
    )

    assert calls["market"] == "csi300"
    assert calls["fields"] == ["$open", "$close", "$volume"]
    assert panel.shape == (2, 2)
    assert panel.field("open").tolist() == [[10.0, 11.0], [20.0, 21.0]]
    np.testing.assert_allclose(panel.field("pre_close"), [[np.nan, 10.5], [np.nan, 19.0]])
    assert np.isnan(panel.field("return")[0, 0])
    assert panel.field("return")[0, 1] == pytest.approx(12.0 / 10.5 - 1.0)
    assert panel.mask("universe_mask").all()
    assert panel.metadata["source"] == "qlib"
