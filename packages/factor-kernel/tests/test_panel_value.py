from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors import FixedPanel
from factor_kernel.factors.panel import (
    ObservedPanelValue,
    PanelDomain,
    PanelDomainInterner,
    PanelValue,
    align_panel_values,
    crop_panel_value,
    panel_value_from_long,
    panel_values_from_long,
)


def test_panel_domain_and_value_are_immutable() -> None:
    domain = PanelDomain(
        pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
        pd.Index([" AAA ", "BBB"]),
        np.array([[True, True], [True, False]]),
    )
    source = np.array([[1.0, np.nan], [3.0, np.nan]])
    value = PanelValue(domain, source)

    assert domain.instruments.tolist() == ["AAA", "BBB"]
    assert not domain.observation_mask.flags.writeable
    layout = domain.observed_history_layout
    assert layout.lengths.tolist() == [2, 1]
    assert layout.packed_positions is not None
    assert layout.packed_positions.tolist() == [[0, 1], [2, -1]]
    assert layout.packed_mask is not None
    assert layout.packed_mask.tolist() == [[True, True], [True, False]]
    assert not layout.lengths.flags.writeable
    assert not layout.packed_positions.flags.writeable
    assert not layout.packed_mask.flags.writeable
    assert not value.values.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        domain.observation_mask[0, 0] = False
    with pytest.raises(ValueError, match="read-only"):
        value.values[0, 0] = 2.0


def test_empty_dense_domain_keeps_its_history_width() -> None:
    domain = PanelDomain(
        pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
        pd.Index([], dtype=object),
        np.empty((0, 2), dtype=bool),
    )

    assert domain.observed_history_layout.is_dense
    assert domain.observed_history_layout.max_length == 2
    assert domain.observed_history_layout.lengths.shape == (0,)


def test_fixed_panel_observed_values_share_one_cached_domain() -> None:
    panel = FixedPanel(
        fields={"close": np.array([[1.0, 2.0]])},
        dates=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
        instruments=pd.Index(["AAA"]),
        masks={"observation_mask": np.array([[True, True]])},
    )

    first = ObservedPanelValue(panel, np.array([[10.0, 20.0]]))
    second = ObservedPanelValue(panel, np.array([[30.0, 40.0]]))

    assert first.domain is panel.observation_domain
    assert second.domain is panel.observation_domain
    assert first.observed_positions is second.observed_positions
    assert first.domain.observed_history_layout is second.domain.observed_history_layout
    assert first.domain.observed_history_layout.is_dense
    assert first.domain.observed_history_layout.packed_positions is None
    assert first.domain.observed_history_layout.max_length == 2


def test_panel_values_from_long_normalizes_one_shared_sparse_domain() -> None:
    frame = pd.DataFrame(
        [
            {"datetime": "2024-01-03", "instrument": " AAA ", "close": 2.0, "volume": 20.0},
            {"datetime": "2024-01-02", "instrument": "BBB", "close": 3.0, "volume": 30.0},
            {"datetime": "2024-01-02", "instrument": "AAA", "close": np.nan, "volume": 10.0},
        ]
    )

    values = panel_values_from_long(frame, value_columns=["close", "volume"])

    assert values["close"].domain is values["volume"].domain
    assert values["close"].domain.observation_mask.tolist() == [
        [True, True],
        [True, False],
    ]
    out = values["close"].to_long(value_name="value")
    assert out[["instrument", "datetime"]].to_dict("records") == [
        {"instrument": "AAA", "datetime": pd.Timestamp("2024-01-02")},
        {"instrument": "BBB", "datetime": pd.Timestamp("2024-01-02")},
        {"instrument": "AAA", "datetime": pd.Timestamp("2024-01-03")},
    ]
    assert np.isnan(out.loc[0, "value"])
    assert out.loc[1:, "value"].tolist() == [3.0, 2.0]


def test_panel_values_from_long_matches_pandas_pivot_on_random_sparse_fields() -> None:
    rng = np.random.default_rng(20260822)
    instruments = pd.Index([f"S{index:02d}" for index in range(7)], name="instrument")
    dates = pd.date_range("2024-01-02", periods=11, freq="B", name="datetime")
    rows, columns = np.indices((len(instruments), len(dates)))
    observed = rng.random(rows.shape) < 0.73
    frame = pd.DataFrame(
        {
            "instrument": instruments.to_numpy()[rows[observed]],
            "datetime": dates.to_numpy()[columns[observed]],
            "left": rng.normal(size=int(observed.sum())),
            "right": rng.normal(size=int(observed.sum())),
        }
    ).sample(frac=1.0, random_state=9)
    frame.loc[frame.index[::9], "right"] = np.nan

    values = panel_values_from_long(frame, value_columns=["left", "right"])

    for field in ("left", "right"):
        expected = (
            frame.pivot(index="instrument", columns="datetime", values=field)
            .reindex(index=instruments, columns=dates)
            .to_numpy(dtype=np.float64)
        )
        np.testing.assert_allclose(values[field].values, expected, equal_nan=True)
    assert values["left"].observation_mask.tolist() == observed.tolist()


def test_panel_domain_interner_reuses_equal_domains() -> None:
    interner = PanelDomainInterner()
    frame = pd.DataFrame(
        {
            "datetime": ["2024-01-02", "2024-01-03"],
            "instrument": ["AAA", "AAA"],
            "value": [1.0, 2.0],
        }
    )

    first = panel_value_from_long(frame, interner=interner)
    second = panel_value_from_long(frame.copy(), interner=interner)

    assert first.domain is second.domain
    assert len(interner) == 1
    assert first.domain.fingerprint == second.domain.fingerprint


def test_panel_domain_interner_keeps_distinct_factual_key_sets() -> None:
    interner = PanelDomainInterner()
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    instruments = pd.Index(["AAA"])

    dense = interner.intern(PanelDomain(dates, instruments, np.array([[True, True]])))
    sparse = interner.intern(PanelDomain(dates, instruments, np.array([[True, False]])))

    assert dense is not sparse
    assert len(interner) == 2


def test_panel_domain_rejects_duplicate_instruments_after_normalization() -> None:
    with pytest.raises(ValueError, match="unique after normalization"):
        PanelDomain(
            pd.DatetimeIndex(["2024-01-02"]),
            pd.Index(["AAA", " AAA "]),
            np.ones((2, 1), dtype=bool),
        )


def test_outer_alignment_preserves_each_side_presence_and_union_domain() -> None:
    left = panel_value_from_long(
        pd.DataFrame(
            {
                "datetime": ["2024-01-02", "2024-01-03"],
                "instrument": ["AAA", "AAA"],
                "value": [1.0, 2.0],
            }
        )
    )
    right = panel_value_from_long(
        pd.DataFrame(
            {
                "datetime": ["2024-01-03", "2024-01-03", "2024-01-04"],
                "instrument": ["AAA", "BBB", "BBB"],
                "value": [10.0, 30.0, 40.0],
            }
        )
    )

    aligned = align_panel_values(left, right, how="outer_union")

    assert aligned.domain.dates.tolist() == list(
        pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    )
    assert aligned.domain.instruments.tolist() == ["AAA", "BBB"]
    assert aligned.domain.observation_mask.tolist() == [
        [True, True, False],
        [False, True, True],
    ]
    assert aligned.left_observation_mask.tolist() == [
        [True, True, False],
        [False, False, False],
    ]
    assert aligned.right_observation_mask.tolist() == [
        [False, True, False],
        [False, True, True],
    ]
    np.testing.assert_allclose(
        aligned.left_values,
        [[1.0, 2.0, np.nan], [np.nan, np.nan, np.nan]],
        equal_nan=True,
    )
    np.testing.assert_allclose(
        aligned.right_values,
        [[np.nan, 10.0, np.nan], [np.nan, 30.0, 40.0]],
        equal_nan=True,
    )


def test_inner_alignment_keeps_only_shared_factual_keys() -> None:
    left = panel_value_from_long(
        pd.DataFrame(
            {
                "datetime": ["2024-01-02", "2024-01-03"],
                "instrument": ["AAA", "AAA"],
                "value": [1.0, 2.0],
            }
        )
    )
    right = panel_value_from_long(
        pd.DataFrame(
            {
                "datetime": ["2024-01-03", "2024-01-03", "2024-01-04"],
                "instrument": ["AAA", "BBB", "BBB"],
                "value": [10.0, 30.0, 40.0],
            }
        )
    )

    aligned = align_panel_values(left, right, how="inner_intersection")

    assert aligned.domain.dates.tolist() == [pd.Timestamp("2024-01-03")]
    assert aligned.domain.instruments.tolist() == ["AAA"]
    assert aligned.domain.observation_mask.tolist() == [[True]]
    assert aligned.left_values.tolist() == [[2.0]]
    assert aligned.right_values.tolist() == [[10.0]]


def test_alignment_same_domain_keeps_values_without_reindexing() -> None:
    values = panel_values_from_long(
        pd.DataFrame(
            {
                "datetime": ["2024-01-02", "2024-01-03"],
                "instrument": ["AAA", "AAA"],
                "left": [1.0, 2.0],
                "right": [3.0, 4.0],
            }
        ),
        value_columns=["left", "right"],
    )

    aligned = align_panel_values(values["left"], values["right"], how="outer_union")

    assert aligned.domain is values["left"].domain
    assert aligned.left_values is values["left"].values
    assert aligned.right_values is values["right"].values


def test_crop_panel_value_stays_in_panel_form_and_preserves_observed_nan() -> None:
    value = panel_value_from_long(
        pd.DataFrame(
            {
                "datetime": ["2024-01-02", "2024-01-03", "2024-01-04"],
                "instrument": ["AAA", "AAA", "AAA"],
                "value": [1.0, np.nan, 3.0],
            }
        )
    )

    cropped = crop_panel_value(
        value,
        start_time="2024-01-03",
        end_time="2024-01-04",
    )

    assert cropped.domain.dates.tolist() == [
        pd.Timestamp("2024-01-03"),
        pd.Timestamp("2024-01-04"),
    ]
    assert cropped.observation_mask.tolist() == [[True, True]]
    assert np.isnan(cropped.values[0, 0])
    assert cropped.values[0, 1] == 3.0
