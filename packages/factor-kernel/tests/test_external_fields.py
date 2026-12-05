"""External (caller-supplied) fields and INDUSTRY_NEUTRALIZE (internal issue #396)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_kernel.data import factor_panel as fp
from factor_kernel.data.qlib import QlibMarketUniverse
from factor_kernel.factors import FactorRunSpec, FactorSpec
from factor_kernel.factors.expr import build_execution_plan
from factor_kernel.factors.expr.evaluator import (
    evaluate_factor_batch,
    evaluate_factor_expression,
)
from factor_kernel.factors.external_fields import (
    ExternalField,
    ExternalFieldSet,
    external_field_entry,
    field_registry_entries,
)

pytestmark = pytest.mark.spec("SPEC-0005")

DATES = pd.bdate_range("2024-01-02", periods=20)
INSTRUMENTS = [f"S{index:02d}" for index in range(9)]


def _run_spec(backend: str = "pandas", **kwargs) -> FactorRunSpec:
    return FactorRunSpec(
        provider_uri="/tmp/qlib-external-fields",
        market="unit",
        start_time=str(DATES[0].date()),
        end_time=str(DATES[-1].date()),
        execution_backend=backend,
        **kwargs,
    )


def _market() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    frame = pd.MultiIndex.from_product(
        [DATES, INSTRUMENTS], names=["datetime", "instrument"]
    ).to_frame(index=False)
    frame["$close"] = 10.0 + rng.normal(size=len(frame)).cumsum() * 0.1
    frame["$open"] = frame["$close"] * (1.0 + rng.normal(scale=0.01, size=len(frame)))
    frame.loc[[3, 40, 77], "$close"] = np.nan  # observed missing values
    return frame.drop(index=[5, 50, 120]).reset_index(drop=True)  # absent keys


def _industry() -> pd.DataFrame:
    frame = pd.MultiIndex.from_product(
        [DATES, INSTRUMENTS], names=["datetime", "instrument"]
    ).to_frame(index=False)
    # G1: S00-S03, G2: S04-S07, G3: S08 alone (a group of one).
    frame["value"] = [
        "G1" if int(i[1:]) < 4 else "G2" if int(i[1:]) < 8 else "G3" for i in frame["instrument"]
    ]
    frame.loc[[10, 61], "value"] = None  # missing labels
    return frame


def _benchmark(offset: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame({"datetime": DATES, "value": 3000.0 + offset + np.arange(len(DATES))})


def _leaf_evaluator(market: pd.DataFrame):
    def evaluate(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        if expression not in market:
            raise AssertionError(f"{expression!r} must not reach the Qlib boundary.")
        return market[["datetime", "instrument", expression]].rename(columns={expression: "value"})

    return evaluate


def _group_demean_oracle(market: pd.DataFrame, industry: pd.DataFrame) -> pd.DataFrame:
    merged = market[["datetime", "instrument", "$close"]].merge(
        industry, on=["datetime", "instrument"], how="left"
    )
    eligible = merged["$close"].notna() & merged["value"].notna()
    merged["oracle"] = np.nan
    merged.loc[eligible, "oracle"] = merged.loc[eligible, "$close"] - merged[eligible].groupby(
        ["datetime", "value"]
    )["$close"].transform("mean")
    return merged


# --- registry -----------------------------------------------------------------


def test_registry_declares_external_fields() -> None:
    external = {
        name: (entry.dtype, entry.scope)
        for name, entry in field_registry_entries().items()
        if entry.provider == "external"
    }
    assert external == {
        "industry": ("category", "instrument"),
        "industry_sector": ("category", "instrument"),
        "industry_subindustry": ("category", "instrument"),
        "benchmark_open": ("float", "date"),
        "benchmark_close": ("float", "date"),
        "market_cap": ("float", "instrument"),
    }
    assert external_field_entry("$close") is None


# --- planning -----------------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "INDUSTRY_NEUTRALIZE($close, $industry)",
        "INDUSTRY_NEUTRALIZE($close, $industry_sector)",
        "INDUSTRY_NEUTRALIZE($close, $industry_subindustry)",
        "TS_RANK(DECAY_LINEAR(TS_CORR(INDUSTRY_NEUTRALIZE($vwap, $industry), $volume, 4), 8), 6)",
        "COUNT($close>$open&&$benchmark_close<$benchmark_open, 50)",
    ],
)
def test_external_field_expressions_are_ready(expression: str) -> None:
    plan = build_execution_plan(expression)
    assert plan.evaluation_status == "ready"
    resolved = plan.resolve(_run_spec())
    assert resolved.runtime_status == "ready"
    assert resolved.numeric_backend_status == "ready"


@pytest.mark.parametrize(
    "expression",
    [
        "$industry",
        "$industry + 1",
        "RANK($industry)",
        "INDUSTRY_NEUTRALIZE($close, $volume)",
        "INDUSTRY_NEUTRALIZE($industry, $industry)",
        "INDUSTRY_NEUTRALIZE($close, ($industry))",
        "IF($close > 0, $industry, $close)",
    ],
)
def test_category_fields_are_only_category_arguments(expression: str) -> None:
    plan = build_execution_plan(expression)
    assert plan.evaluation_status == "blocked"
    assert plan.evaluation_reason_code == "invalid_category_field_usage"


def _qlib_boundaries(node) -> list[str]:
    if node.runtime_route == "qlib":
        return [node.raw_expression]
    return [expr for child in node.children for expr in _qlib_boundaries(child)]


@pytest.mark.parametrize(
    "expression",
    [
        "COUNT($benchmark_close<$benchmark_open, 50)",
        "TS_MEAN($benchmark_close, 5) / $close",
        "IF($benchmark_close > $benchmark_open, $close, $open)",
    ],
)
def test_external_fields_never_reach_a_qlib_boundary(expression: str) -> None:
    resolved = build_execution_plan(expression).resolve(_run_spec())
    assert resolved.runtime_status == "ready"
    boundaries = _qlib_boundaries(resolved.root)
    assert all("$benchmark" not in boundary for boundary in boundaries), boundaries


def test_numpy_request_keeps_the_numpy_backend() -> None:
    resolved = build_execution_plan("INDUSTRY_NEUTRALIZE($close, $industry)").resolve(
        _run_spec("numpy")
    )
    assert resolved.root.numeric_backend == "numpy"
    assert resolved.root.numeric_backend_reason_code is None


# --- evaluation ---------------------------------------------------------------


@pytest.mark.parametrize("backend", ["pandas", "numpy"])
@pytest.mark.parametrize(
    "history",
    [
        {},
        {"history_policy": "instrument_observation_continuity", "history_start_time": "2024-01-02"},
    ],
)
def test_industry_neutralize_matches_groupby_oracle(backend: str, history: dict) -> None:
    market, industry = _market(), _industry()
    actual = evaluate_factor_expression(
        "INDUSTRY_NEUTRALIZE($close, $industry)",
        _run_spec(backend, **history),
        qlib_evaluator=_leaf_evaluator(market),
        external_fields={"industry": industry},
    )
    oracle = _group_demean_oracle(market, industry)
    joined = actual.merge(oracle, on=["datetime", "instrument"], how="outer", indicator=True)

    assert (joined["_merge"] == "both").all()
    assert (joined["value_x"].isna() == joined["oracle"].isna()).all()
    np.testing.assert_allclose(
        joined["value_x"].dropna(), joined["oracle"].dropna(), rtol=0, atol=1e-12
    )
    singleton = joined.loc[joined["value_y"] == "G3", "value_x"].dropna()
    assert len(singleton) and (singleton == 0.0).all()


def test_external_values_never_add_keys() -> None:
    market = _market()
    industry = pd.concat(
        [
            _industry(),
            pd.DataFrame(
                {
                    "datetime": [DATES[0], pd.Timestamp("2023-12-29")],
                    "instrument": ["NOT_IN_MARKET", "S00"],
                    "value": ["G1", "G1"],
                }
            ),
        ],
        ignore_index=True,
    )
    actual = evaluate_factor_expression(
        "INDUSTRY_NEUTRALIZE($close, $industry)",
        _run_spec(),
        qlib_evaluator=_leaf_evaluator(market),
        external_fields={"industry": industry},
    )
    assert len(actual) == len(market)
    assert set(actual["instrument"]) == set(market["instrument"])


def test_date_scoped_field_broadcasts_and_keeps_gaps_missing() -> None:
    market = _market()
    benchmark = _benchmark().drop(index=[4]).reset_index(drop=True)
    actual = evaluate_factor_expression(
        "$benchmark_close",
        _run_spec(),
        qlib_evaluator=_leaf_evaluator(market),
        external_fields={"benchmark_close": benchmark},
    )
    expected = market[["datetime", "instrument"]].merge(benchmark, on="datetime", how="left")
    joined = actual.merge(expected, on=["datetime", "instrument"])
    assert len(joined) == len(market)
    assert (joined["value_x"].isna() == joined["value_y"].isna()).all()
    assert joined.loc[joined["datetime"] == DATES[4], "value_x"].isna().all()
    np.testing.assert_array_equal(joined["value_x"].dropna(), joined["value_y"].dropna())


def test_unsupplied_external_field_fails_closed_without_affecting_the_batch() -> None:
    batch = evaluate_factor_batch(
        [
            FactorSpec(
                factor_id="neutral",
                factor_name="neutral",
                expression="INDUSTRY_NEUTRALIZE($close, $industry)",
            ),
            FactorSpec(factor_id="plain", factor_name="plain", expression="RANK($close)"),
        ],
        _run_spec(),
        qlib_evaluator=_leaf_evaluator(_market()),
    )
    neutral, plain = batch.results
    assert neutral.status == "evaluation_error"
    assert "missing_field_dependency" in neutral.error
    assert plain.status == "success"


def test_batch_and_factor_stats_record_external_identity_and_coverage(tmp_path: Path) -> None:
    industry = _industry()
    batch = evaluate_factor_batch(
        [
            FactorSpec(
                factor_id="neutral",
                factor_name="neutral",
                expression="INDUSTRY_NEUTRALIZE($close, $industry)",
            )
        ],
        _run_spec(),
        qlib_evaluator=_leaf_evaluator(_market()),
        external_fields={"industry": industry},
        cache_dir=tmp_path,
    )
    (result,) = batch.results
    supplied = ExternalField.from_frame("industry", industry)
    assert result.status == "success"
    assert result.stats["external_fields"] == {"industry": supplied.content_sha256}
    # The on-disk cache key ignores external values, so these plans bypass it.
    assert result.stats["cache_key"] is None
    record = batch.stats["external_fields"]["industry"]
    assert record["content_sha256"] == supplied.content_sha256
    assert record["num_categories"] == 3
    assert record["coverage"]["observed_cells"] == len(_market())
    assert record["coverage"]["covered_cells"] < record["coverage"]["observed_cells"]


# --- input validation -----------------------------------------------------------


def test_only_registered_external_fields_may_be_supplied() -> None:
    with pytest.raises(ValueError, match="not an external field"):
        ExternalField.from_frame("close", _benchmark())


@pytest.mark.parametrize(
    ("name", "frame", "message"),
    [
        ("industry", _industry().drop(columns=["instrument"]), "missing columns"),
        ("industry", pd.concat([_industry(), _industry().head(1)]), "duplicate"),
        ("benchmark_close", _benchmark().assign(value="x"), "non-numeric"),
    ],
)
def test_external_field_frames_are_validated(name: str, frame: pd.DataFrame, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ExternalField.from_frame(name, frame)


def test_content_digest_tracks_values_not_row_order() -> None:
    industry = _industry()
    base = ExternalField.from_frame("industry", industry).content_sha256
    shuffled = industry.sample(frac=1.0, random_state=3)
    relabelled = industry.assign(value=industry["value"].replace({"G3": "G2"}))

    assert ExternalField.from_frame("industry", shuffled).content_sha256 == base
    assert ExternalField.from_frame("industry", relabelled).content_sha256 != base


def test_external_field_set_rejects_duplicates() -> None:
    field = ExternalField.from_frame("industry", _industry())
    with pytest.raises(ValueError, match="twice"):
        ExternalFieldSet([field, field])


# --- factor panel -----------------------------------------------------------------


def _panel_kwargs(tmp_path: Path) -> dict:
    return {
        "factor_set": "wq101",
        "meta": {},
        "provider_uri": str(tmp_path / "qlib"),
        "market": "csi300",
        "start_time": "2024-01-01",
        "end_time": "2024-01-31",
        "freq": "day",
        "region": "cn",
        "panel_cfg": {},
        "return_diagnostics": True,
    }


def test_factor_panel_blocks_factors_whose_external_fields_are_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factors = [
        {"factor_id": "wq101_001", "canonical_expression": "RANK($close)"},
        {"factor_id": "wq101_059", "canonical_expression": "INDUSTRY_NEUTRALIZE($vwap, $industry)"},
    ]
    seen: dict = {}

    def fake_evaluate(specs, run_spec, **kwargs):
        seen["ids"] = [spec.factor_id for spec in specs]
        seen["external_fields"] = kwargs.get("external_fields")
        panel = pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02"]),
                "instrument": ["SH600000"],
                "factor_value": [1.0],
            }
        )
        return SimpleNamespace(
            results=[SimpleNamespace(spec=spec, status="success", panel=panel) for spec in specs],
            stats={"external_fields": {}},
        )

    monkeypatch.setattr("factor_kernel.data.factor_panel.evaluate_factor_batch", fake_evaluate)

    _, columns, _, diagnostics = fp.compute_canonical_factor_panel(
        factors, **_panel_kwargs(tmp_path)
    )
    assert seen["ids"] == ["wq101_001"]
    assert columns == ["wq101_001"]
    assert diagnostics["blocked_factors"] == [
        {
            "factor_id": "wq101_059",
            "reason_code": "external_field_not_supplied",
            "fields": "industry",
        }
    ]

    _, columns, _, diagnostics = fp.compute_canonical_factor_panel(
        factors,
        **_panel_kwargs(tmp_path),
        external_fields={"industry": _industry()},
    )
    assert seen["ids"] == ["wq101_001", "wq101_059"]
    assert isinstance(seen["external_fields"], ExternalFieldSet)
    assert diagnostics["blocked_factors"] == []


def test_group_labels_follow_the_neutralized_series_domain() -> None:
    market = _market()
    # $open is served on a narrower domain than the $close template: one whole
    # instrument and one whole date are absent, so the row/column positions differ.
    opened = market[(market["instrument"] != "S03") & (market["datetime"] != DATES[2])]
    opened = opened.reset_index(drop=True)

    def evaluate(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        frame = opened if expression == "$open" else market
        return frame[["datetime", "instrument", expression]].rename(columns={expression: "value"})

    industry = _industry()
    actual = evaluate_factor_expression(
        "INDUSTRY_NEUTRALIZE($open, $industry)",
        _run_spec("numpy"),
        qlib_evaluator=evaluate,
        external_fields={"industry": industry},
    )
    oracle = _group_demean_oracle(
        opened.rename(columns={"$open": "x"}).assign(**{"$close": lambda f: f["x"]}), industry
    )
    joined = actual.merge(oracle, on=["datetime", "instrument"], how="outer", indicator=True)
    assert len(actual) == len(opened)
    assert (joined["_merge"] == "both").all()
    np.testing.assert_allclose(joined["value_x"].dropna(), joined["oracle"].dropna(), atol=1e-12)


def _without_membership(monkeypatch: pytest.MonkeyPatch) -> None:
    """These provider fakes serve one fixed instrument set with no membership spans."""
    from factor_kernel.factors.expr import evaluator as evaluator_module

    def universe(run_spec: FactorRunSpec, state=None):
        empty = QlibMarketUniverse(
            run_spec.market,
            str(run_spec.start_time),
            str(run_spec.end_time),
            pd.DatetimeIndex([]),
            {},
        )
        return empty, None

    monkeypatch.setattr(evaluator_module, "_provider_universe", universe)


def test_on_disk_cache_never_serves_stale_external_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from factor_kernel.factors.expr import evaluator as evaluator_module

    market = _market()

    def load_features(**kwargs) -> pd.DataFrame:
        return market[["datetime", "instrument", *kwargs["fields"]]].copy()

    monkeypatch.setattr(evaluator_module, "load_qlib_features", load_features)
    _without_membership(monkeypatch)
    specs = [
        FactorSpec(
            factor_id="neutral",
            factor_name="neutral",
            expression="INDUSTRY_NEUTRALIZE($close, $industry)",
        ),
        FactorSpec(factor_id="plain", factor_name="plain", expression="RANK($close)"),
    ]

    def run(labels: pd.DataFrame) -> pd.Series:
        batch = evaluate_factor_batch(
            specs, _run_spec(), external_fields={"industry": labels}, cache_dir=tmp_path
        )
        assert [result.status for result in batch.results] == ["success", "success"]
        return batch.results[0].panel.set_index(["datetime", "instrument"])["factor_value"]

    first = run(_industry())
    # Only the plain factor may persist; the cache key cannot see external values.
    assert len(list(tmp_path.glob("*.parquet"))) == 1
    second = run(_industry().assign(value="ONE_GROUP"))
    assert len(list(tmp_path.glob("*.parquet"))) == 1
    both = first.notna() & second.reindex(first.index).notna()
    assert both.any()
    assert not np.allclose(first[both], second.reindex(first.index)[both])


@pytest.mark.parametrize("backend", ["pandas", "numpy"])
def test_date_scoped_field_behaves_like_the_same_values_served_by_qlib(backend: str) -> None:
    """An external field must be indistinguishable from a Qlib field with equal values."""
    market = _market()
    benchmark = _benchmark()
    as_qlib = market.merge(benchmark, on="datetime", how="left").rename(columns={"value": "$vwap"})
    evaluate = _leaf_evaluator(as_qlib)
    run_spec = _run_spec(backend)
    external = evaluate_factor_expression(
        "TS_SUM($benchmark_close, 3) - DELAY($benchmark_close, 2)",
        run_spec,
        qlib_evaluator=evaluate,
        external_fields={"benchmark_close": benchmark},
    )
    served = evaluate_factor_expression(
        "TS_SUM(WMA_EXP_DECAY($vwap, 1, 0.5), 3) - DELAY(WMA_EXP_DECAY($vwap, 1, 0.5), 2)",
        run_spec,
        qlib_evaluator=evaluate,
    )
    pd.testing.assert_frame_equal(
        external.reset_index(drop=True), served.reset_index(drop=True), check_exact=True
    )


def test_coverage_is_independent_of_factor_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rolling lookback widens the provider window; coverage must not see it."""
    from factor_kernel.factors.expr import evaluator as evaluator_module

    market = _market()

    def load_features(**kwargs) -> pd.DataFrame:
        start, end = pd.Timestamp(kwargs["start_time"]), pd.Timestamp(kwargs["end_time"])
        window = market[(market["datetime"] >= start) & (market["datetime"] <= end)]
        return window[["datetime", "instrument", *kwargs["fields"]]].copy()

    def history_start(run_spec: FactorRunSpec, lookback: int) -> str:
        position = list(DATES).index(pd.Timestamp(run_spec.start_time))
        return str(DATES[max(0, position - lookback)].date())

    monkeypatch.setattr(evaluator_module, "load_qlib_features", load_features)
    monkeypatch.setattr(evaluator_module, "_provider_history_start_time", history_start)
    _without_membership(monkeypatch)
    run_spec = FactorRunSpec(
        provider_uri="/tmp/qlib-external-fields",
        market="unit",
        start_time=str(DATES[8].date()),
        end_time=str(DATES[-1].date()),
    )
    expressions = ["$benchmark_close", "TS_SUM($benchmark_close, 5)"]
    coverages = []
    for order in (expressions, expressions[::-1]):
        batch = evaluate_factor_batch(
            [
                FactorSpec(factor_id=f"f{i}", factor_name=f"f{i}", expression=e)
                for i, e in enumerate(order)
            ],
            run_spec,
            external_fields={"benchmark_close": _benchmark()},
        )
        assert [result.status for result in batch.results] == ["success", "success"]
        coverages.append(batch.stats["external_fields"]["benchmark_close"]["coverage"])

    in_window = market[market["datetime"] >= DATES[8]]
    assert coverages[0] == coverages[1]
    assert coverages[0]["observed_cells"] == len(in_window)


def test_direct_construction_cannot_disagree_with_the_registry() -> None:
    date_scoped = pd.DataFrame({"datetime": DATES, "value": np.arange(len(DATES), dtype=float)})
    # `industry` is category/instrument in the registry: a date-scoped frame is rejected.
    with pytest.raises(ValueError, match="missing columns"):
        ExternalField(name="industry", frame=date_scoped)
    with pytest.raises(TypeError):
        ExternalField(name="industry", frame=_industry(), scope="date", dtype="float")
    with pytest.raises(ValueError, match="not an external field"):
        ExternalField(name="close", frame=date_scoped)

    direct = ExternalField(name="$INDUSTRY", frame=_industry().sample(frac=1.0, random_state=1))
    via_frame = ExternalField.from_frame("industry", _industry())
    assert (direct.name, direct.scope, direct.dtype) == ("industry", "instrument", "category")
    assert direct.content_sha256 == via_frame.content_sha256
    assert ExternalFieldSet([direct]).get("industry") is direct


# --- factor panel: loader and wide category evaluation (internal issue #396 PR 2) --------------

WIDE = [f"S{index:02d}" for index in range(12)]
NARROW = WIDE[:6]


def _two_market_frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    frame = pd.MultiIndex.from_product([DATES, WIDE], names=["datetime", "instrument"]).to_frame(
        index=False
    )
    frame["$close"] = 10.0 + rng.normal(size=len(frame)).cumsum() * 0.1
    return frame


def _two_market_industry() -> pd.DataFrame:
    frame = pd.MultiIndex.from_product([DATES, WIDE], names=["datetime", "instrument"]).to_frame(
        index=False
    )
    # Each group straddles the narrow universe: three narrow + three wide-only members.
    frame["value"] = ["G1" if int(i[1:]) % 6 < 3 else "G2" for i in frame["instrument"]]
    return frame


def _patch_two_markets(monkeypatch: pytest.MonkeyPatch, market_frame: pd.DataFrame) -> None:
    from factor_kernel.factors.expr import evaluator as evaluator_module

    def load_features(**kwargs) -> pd.DataFrame:
        universe = {"narrow": NARROW, "wide": WIDE, "partial": WIDE[1:]}[kwargs["market"]]
        start, end = pd.Timestamp(kwargs["start_time"]), pd.Timestamp(kwargs["end_time"])
        rows = market_frame[
            market_frame["instrument"].isin(universe)
            & (market_frame["datetime"] >= start)
            & (market_frame["datetime"] <= end)
        ]
        return rows[["datetime", "instrument", *kwargs["fields"]]].copy()

    def history_start(run_spec: FactorRunSpec, lookback: int) -> str:
        position = list(DATES).index(pd.Timestamp(run_spec.start_time))
        return str(DATES[max(0, position - lookback)].date())

    def load_universe(**kwargs) -> QlibMarketUniverse:
        # A fake market is a fixed instrument set: every one is a member on
        # every provider day of the range.
        instruments = {"narrow": NARROW, "wide": WIDE, "partial": WIDE[1:]}[kwargs["market"]]
        start, end = pd.Timestamp(kwargs["start_time"]), pd.Timestamp(kwargs["end_time"])
        calendar = DATES[(DATES >= start) & (DATES <= end)]
        spans = {name: ((calendar[0], calendar[-1]),) for name in instruments}
        return QlibMarketUniverse(kwargs["market"], str(start), str(end), calendar, spans)

    monkeypatch.setattr(evaluator_module, "load_qlib_features", load_features)
    monkeypatch.setattr(evaluator_module, "load_qlib_universe", load_universe)
    monkeypatch.setattr(evaluator_module, "_provider_history_start_time", history_start)
    monkeypatch.setattr("factor_kernel.data.factor_panel.load_qlib_features", load_features)


def _two_market_panel(
    tmp_path: Path,
    loader,
    *,
    wide: bool = True,
    wide_market: str = "wide",
    factors: list[dict] | None = None,
    external_fields=None,
):
    factors = factors or [
        {
            "factor_id": "wq101_901",
            "canonical_expression": "INDUSTRY_NEUTRALIZE($close, $industry)",
        },
        {"factor_id": "wq101_902", "canonical_expression": "RANK($close)"},
        {
            "factor_id": "wq101_903",
            # A local-only window-3 operator: two provider days before the start.
            "canonical_expression": "INDUSTRY_NEUTRALIZE(WMA_EXP_DECAY($close, 3, 0.5), $industry)",
        },
        {"factor_id": "wq101_904", "canonical_expression": "$benchmark_close / $close"},
    ]
    return fp.compute_canonical_factor_panel(
        factors,
        factor_set="wq101",
        meta={},
        provider_uri=str(tmp_path / "qlib"),
        market="narrow",
        start_time=str(DATES[5].date()),
        end_time=str(DATES[-1].date()),
        freq="day",
        region="cn",
        panel_cfg={"category_evaluation_market": wide_market} if wide else {},
        return_diagnostics=True,
        external_fields_loader=loader,
        external_fields=external_fields,
    )


def test_category_factors_use_the_wide_universe_and_keep_narrow_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _two_market_frame()
    _patch_two_markets(monkeypatch, market)
    industry = _two_market_industry()
    requests = []

    def loader(request):
        requests.append(request)
        return {"industry": industry, "benchmark_close": _benchmark()}

    panel, columns, _, diagnostics = _two_market_panel(tmp_path, loader)

    # One request per evaluation universe: the output-universe batch reads the
    # benchmark, the wide batch reads the industry.
    plain, wide = requests
    assert (plain.fields, plain.market) == (("benchmark_close",), "narrow")
    assert (wide.fields, wide.market) == (("industry",), "wide")
    assert plain.start_time == str(DATES[5].date())
    # The window-3 factor reads two provider days before the public start.
    assert wide.start_time == str(DATES[3].date())
    assert [r["market"] for r in diagnostics["external_field_requests"]] == ["narrow", "wide"]
    assert diagnostics["category_evaluation_market"] == "wide"
    assert diagnostics["category_evaluated_factors"] == ["wq101_901", "wq101_903"]
    in_window = market[market["datetime"] >= DATES[5]]
    assert diagnostics["category_key_check"] == {
        "output_keys": int(in_window["instrument"].isin(NARROW).sum()),
        "wide_keys": len(in_window),
        "output_keys_missing_from_wide": 0,
        "output_key_coverage": 1.0,
        "min_key_coverage": 1.0,
        "missing_instruments": [],
        "num_missing_instruments": 0,
    }
    assert columns == ["wq101_901", "wq101_902", "wq101_903", "wq101_904"]
    assert set(panel["instrument"]) == set(NARROW)
    # Coverage of each field comes from the batch that read it (wide for industry).
    coverage = {name: record["coverage"] for name, record in diagnostics["external_fields"].items()}
    assert coverage["industry"]["observed_cells"] == len(market[market["datetime"] >= DATES[5]])
    assert coverage["benchmark_close"]["observed_cells"] == len(
        market[(market["datetime"] >= DATES[5]) & market["instrument"].isin(NARROW)]
    )

    window = market[market["datetime"] >= DATES[5]]
    wide = window.merge(industry, on=["datetime", "instrument"])
    wide["oracle"] = wide["$close"] - wide.groupby(["datetime", "value"])["$close"].transform(
        "mean"
    )
    narrow = window[window["instrument"].isin(NARROW)].copy()
    narrow["rank"] = narrow.groupby("datetime")["$close"].rank(pct=True)
    joined = panel.merge(wide, on=["datetime", "instrument"]).merge(
        narrow[["datetime", "instrument", "rank"]], on=["datetime", "instrument"]
    )
    np.testing.assert_allclose(joined["wq101_901"], joined["oracle"], atol=1e-12)
    np.testing.assert_allclose(joined["wq101_902"], joined["rank"], atol=1e-12)


def test_without_wide_market_everything_runs_on_the_output_universe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = _two_market_frame()
    _patch_two_markets(monkeypatch, market)
    requests = []

    def loader(request):
        requests.append(request)
        return {"industry": _two_market_industry(), "benchmark_close": _benchmark()}

    panel, _, _, diagnostics = _two_market_panel(tmp_path, loader, wide=False)
    assert requests[0].market == "narrow"
    assert diagnostics["category_evaluation_market"] is None
    window = market[(market["datetime"] >= DATES[5]) & market["instrument"].isin(NARROW)]
    narrow = window.merge(_two_market_industry(), on=["datetime", "instrument"])
    narrow["oracle"] = narrow["$close"] - narrow.groupby(["datetime", "value"])["$close"].transform(
        "mean"
    )
    joined = panel.merge(narrow, on=["datetime", "instrument"])
    np.testing.assert_allclose(joined["wq101_901"], joined["oracle"], atol=1e-12)


def test_fields_the_loader_cannot_supply_block_their_factors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_two_markets(monkeypatch, _two_market_frame())
    _, columns, _, diagnostics = _two_market_panel(
        tmp_path, lambda request: {"industry": _two_market_industry()}
    )
    assert columns == ["wq101_901", "wq101_902", "wq101_903"]
    assert diagnostics["blocked_factors"] == [
        {
            "factor_id": "wq101_904",
            "reason_code": "external_field_not_supplied",
            "fields": "benchmark_close",
        }
    ]
    assert set(diagnostics["external_fields"]) == {"industry"}


def test_whole_category_expression_ranks_over_the_wide_universe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin it: RANK around INDUSTRY_NEUTRALIZE ranks over the wide universe, not the output one.

    A node-level split (only the neutralize subtree wide) would change these
    values; that would be a deliberate semantic change, not a refactor.
    """
    market = _two_market_frame()
    _patch_two_markets(monkeypatch, market)
    industry = _two_market_industry()
    panel, columns, _, _ = _two_market_panel(
        tmp_path,
        lambda request: {"industry": industry},
        factors=[
            {
                "factor_id": "wq101_905",
                "canonical_expression": "RANK(INDUSTRY_NEUTRALIZE($close, $industry))",
            }
        ],
    )
    window = market[market["datetime"] >= DATES[5]].merge(industry, on=["datetime", "instrument"])
    window["neutral"] = window["$close"] - window.groupby(["datetime", "value"])[
        "$close"
    ].transform("mean")
    window["wide_rank"] = window.groupby("datetime")["neutral"].rank(pct=True)
    narrow = window[window["instrument"].isin(NARROW)].copy()
    narrow["narrow_rank"] = narrow.groupby("datetime")["neutral"].rank(pct=True)
    joined = panel.merge(narrow, on=["datetime", "instrument"])

    assert columns == ["wq101_905"]
    assert len(joined) == len(narrow)
    np.testing.assert_allclose(joined["wq101_905"], joined["wide_rank"], atol=1e-12)
    assert not np.allclose(joined["wq101_905"], joined["narrow_rank"])


def test_wide_market_must_cover_the_output_market(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`partial` lacks S00, one of six narrow instruments: 5/6 coverage."""
    _patch_two_markets(monkeypatch, _two_market_frame())

    def loader(request):
        return {"industry": _two_market_industry(), "benchmark_close": _benchmark()}

    with pytest.raises(ValueError, match="below category_min_key_coverage"):
        _two_market_panel(tmp_path, loader, wide_market="partial")

    panel, _, _, diagnostics = fp.compute_canonical_factor_panel(
        [
            {
                "factor_id": "wq101_901",
                "canonical_expression": "INDUSTRY_NEUTRALIZE($close, $industry)",
            }
        ],
        factor_set="wq101",
        meta={},
        provider_uri=str(tmp_path / "qlib"),
        market="narrow",
        start_time=str(DATES[5].date()),
        end_time=str(DATES[-1].date()),
        freq="day",
        region="cn",
        panel_cfg={"category_evaluation_market": "partial", "category_min_key_coverage": 0.8},
        return_diagnostics=True,
        external_fields_loader=loader,
    )
    check = diagnostics["category_key_check"]
    assert check["missing_instruments"] == ["S00"]
    assert check["output_key_coverage"] == pytest.approx(5 / 6)
    # Uncovered keys stay out of the factor, never filled.
    assert "S00" not in set(panel["instrument"])


def test_external_fields_and_loader_are_mutually_exclusive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not both"):
        _two_market_panel(
            tmp_path,
            lambda request: {"industry": _two_market_industry()},
            external_fields={"industry": _two_market_industry()},
        )


def test_instrument_fields_sit_on_the_universe_that_evaluates_the_factor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plain factor reading $market_cap must get output-universe keys, not wide ones.

    `partial` (the wide universe) lacks S00. A single request on the wide keys
    would leave S00's cap missing for a factor evaluated on `narrow` (internal #400).
    """
    market = _two_market_frame()
    _patch_two_markets(monkeypatch, market)
    caps_by_market = {}

    def loader(request):
        universe = {"narrow": NARROW, "partial": WIDE[1:]}[request.market]
        frame = pd.MultiIndex.from_product(
            [DATES, universe], names=["datetime", "instrument"]
        ).to_frame(index=False)
        caps = frame.assign(value=1.0e10)
        caps_by_market[request.market] = request.fields
        fields = {"market_cap": caps}
        if "industry" in request.fields:
            fields["industry"] = _two_market_industry()
        return fields

    # category_min_key_coverage must allow the missing S00 for this setup.
    panel, columns, _, diagnostics = fp.compute_canonical_factor_panel(
        [
            {"factor_id": "wq101_056", "canonical_expression": "$market_cap / $close"},
            {
                "factor_id": "wq101_901",
                "canonical_expression": "INDUSTRY_NEUTRALIZE($close, $industry)",
            },
        ],
        factor_set="wq101",
        meta={},
        provider_uri=str(tmp_path / "qlib"),
        market="narrow",
        start_time=str(DATES[5].date()),
        end_time=str(DATES[-1].date()),
        freq="day",
        region="cn",
        panel_cfg={"category_evaluation_market": "partial", "category_min_key_coverage": 0.8},
        return_diagnostics=True,
        external_fields_loader=loader,
    )
    assert caps_by_market == {"narrow": ("market_cap",), "partial": ("industry",)}
    s00 = panel[panel["instrument"] == "S00"]
    assert len(s00) and s00["wq101_056"].notna().all()
    assert diagnostics["external_fields"]["market_cap"]["coverage"]["coverage_ratio"] == 1.0
