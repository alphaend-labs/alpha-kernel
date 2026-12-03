import pandas as pd

from model_bench.data import dataset
from model_bench.data.labels import add_future_return_labels


def test_add_future_return_labels_respects_split_boundaries() -> None:
    df = pd.DataFrame(
        [
            {"datetime": "2024-01-01", "instrument": "AAA", "split": "train", "close": 10.0},
            {"datetime": "2024-01-02", "instrument": "AAA", "split": "train", "close": 11.0},
            {"datetime": "2024-01-03", "instrument": "AAA", "split": "train", "close": 12.0},
            {"datetime": "2024-01-04", "instrument": "AAA", "split": "train", "close": 13.0},
            {"datetime": "2024-01-05", "instrument": "AAA", "split": "valid", "close": 100.0},
            {"datetime": "2024-01-06", "instrument": "AAA", "split": "valid", "close": 101.0},
            {"datetime": "2024-01-07", "instrument": "AAA", "split": "valid", "close": 102.0},
            {"datetime": "2024-01-08", "instrument": "AAA", "split": "valid", "close": 103.0},
        ]
    )

    labeled_df, label_cols = add_future_return_labels(
        df,
        close_col="close",
        horizons=[1],
        trade_delay=1,
        instrument_col="instrument",
        date_col="datetime",
        split_col="split",
    )

    assert label_cols == ["label_1d"]

    train_tail = labeled_df[
        (labeled_df["split"] == "train") & (labeled_df["datetime"] == pd.Timestamp("2024-01-03"))
    ]
    valid_tail = labeled_df[
        (labeled_df["split"] == "valid") & (labeled_df["datetime"] == pd.Timestamp("2024-01-07"))
    ]

    assert len(train_tail) == 1
    assert len(valid_tail) == 1
    assert pd.isna(train_tail.iloc[0]["label_1d"])
    assert pd.isna(valid_tail.iloc[0]["label_1d"])

    first_train = labeled_df[
        (labeled_df["split"] == "train") & (labeled_df["datetime"] == pd.Timestamp("2024-01-01"))
    ].iloc[0]
    first_valid = labeled_df[
        (labeled_df["split"] == "valid") & (labeled_df["datetime"] == pd.Timestamp("2024-01-05"))
    ].iloc[0]

    assert first_train["label_1d"] == 12.0 / 11.0 - 1.0
    assert first_valid["label_1d"] == 102.0 / 101.0 - 1.0


def test_feature_panel_builds_labels_before_tradability_filter(monkeypatch) -> None:
    raw = pd.DataFrame(
        [
            {"datetime": "2024-01-01", "instrument": "AAA", "close": 10.0},
            {"datetime": "2024-01-02", "instrument": "AAA", "close": 11.0},
            {"datetime": "2024-01-03", "instrument": "AAA", "close": 12.0},
            {"datetime": "2024-01-04", "instrument": "AAA", "close": 13.0},
        ]
    )

    monkeypatch.setattr(
        dataset,
        "load_raw_kline_data",
        lambda **_: (raw.copy(), ["close"], {"$close": "close"}),
    )
    monkeypatch.setattr(dataset, "maybe_join_reference_data", lambda df, *_, **__: (df, {}))
    monkeypatch.setattr(
        dataset,
        "assign_time_split",
        lambda df, **_: df.assign(split="train"),
    )
    monkeypatch.setattr(
        dataset,
        "apply_trading_filters",
        lambda df, **_: (df[df["datetime"] != "2024-01-02"].copy(), {"enabled": True}),
    )
    monkeypatch.setattr(dataset, "validate_feature_panel", lambda *_, **__: None)
    monkeypatch.setattr(dataset, "write_parquet_with_spec", lambda *_, **__: None)
    monkeypatch.setattr(dataset, "save_json", lambda *_, **__: None)

    config = {
        "data": {
            "provider_uri": "unused",
            "market": "unused",
            "start_time": "2024-01-01",
            "end_time": "2024-01-04",
        },
        "features": {"input_type": "raw_kline"},
        "labels": {"horizons": [1], "trade_delay": 1},
        "split": {},
        "outputs": {"feature_panel_path": "unused.parquet", "feature_mapping_path": "unused.json"},
        "trading_filter": {"enabled": True, "drop_new_listing": False},
        "preprocess": {"enabled": False},
    }

    panel, _, _ = dataset.build_feature_panel(config)
    first = panel.loc[panel["datetime"] == "2024-01-01", "label_1d"].iloc[0]
    assert first == 12.0 / 11.0 - 1.0


def test_strict_labels_use_full_calendar_and_purge_split_boundaries() -> None:
    rows = []
    full_calendar = [
        ("2021-12-29", 10.0),
        ("2021-12-30", 11.0),
        ("2021-12-31", 12.0),
        ("2022-01-04", 13.0),
        ("2022-01-05", 14.0),
        ("2022-01-06", 15.0),
        ("2022-01-07", 16.0),
    ]
    for date, close in full_calendar:
        rows.append(
            {
                "datetime": date,
                "instrument": "AAA",
                "split": "valid" if date <= "2021-12-31" else "test",
                "close": close,
            }
        )
    for date, close in full_calendar:
        if date == "2021-12-31":
            continue
        rows.append(
            {
                "datetime": date,
                "instrument": "BBB",
                "split": "valid" if date <= "2021-12-31" else "test",
                "close": close + 10.0,
            }
        )

    from model_bench.data.labels import add_strict_future_return_labels

    labeled, label_cols, audit = add_strict_future_return_labels(
        pd.DataFrame(rows), horizons=[1, 2], trade_delay=1
    )
    labeled = labeled.set_index(["instrument", "datetime"])

    assert label_cols == ["label_1d", "label_2d"]
    assert labeled.loc[("AAA", pd.Timestamp("2021-12-29")), "label_1d"] == 12.0 / 11.0 - 1.0
    assert pd.isna(labeled.loc[("AAA", pd.Timestamp("2021-12-30")), "label_1d"])
    assert pd.isna(labeled.loc[("AAA", pd.Timestamp("2021-12-31")), "label_1d"])
    assert pd.isna(labeled.loc[("BBB", pd.Timestamp("2021-12-29")), "label_1d"])
    assert pd.isna(labeled.loc[("AAA", pd.Timestamp("2021-12-29")), "label_2d"])
    assert pd.isna(labeled.loc[("AAA", pd.Timestamp("2022-01-06")), "label_1d"])

    boundary = audit["boundaries"]["valid_to_test"]["horizons"]["label_1d"]
    assert boundary["crossing_sample_count"] == 3
    assert boundary["cleared_count"] == 2
    assert boundary["retained_count"] == 1
    assert boundary["cleared_label_start_date"] == "2021-12-31 00:00:00"
    assert boundary["cleared_label_end_date"] == "2022-01-05 00:00:00"


def test_strict_valid_labels_are_invariant_to_test_price_changes() -> None:
    from model_bench.data.labels import add_strict_future_return_labels

    frame = pd.DataFrame(
        [
            {"datetime": "2021-12-29", "instrument": "AAA", "split": "valid", "close": 10.0},
            {"datetime": "2021-12-30", "instrument": "AAA", "split": "valid", "close": 11.0},
            {"datetime": "2021-12-31", "instrument": "AAA", "split": "valid", "close": 12.0},
            {"datetime": "2022-01-04", "instrument": "AAA", "split": "test", "close": 13.0},
            {"datetime": "2022-01-05", "instrument": "AAA", "split": "test", "close": 14.0},
        ]
    )
    changed = frame.copy()
    changed.loc[changed["split"] == "test", "close"] = [130.0, 140.0]

    original, _, _ = add_strict_future_return_labels(frame, horizons=[1], trade_delay=1)
    mutated, _, _ = add_strict_future_return_labels(changed, horizons=[1], trade_delay=1)
    original_valid = original.loc[original["split"] == "valid", "label_1d"]
    mutated_valid = mutated.loc[mutated["split"] == "valid", "label_1d"]
    pd.testing.assert_series_equal(
        original_valid.reset_index(drop=True), mutated_valid.reset_index(drop=True)
    )
