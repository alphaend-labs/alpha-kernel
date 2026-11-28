from __future__ import annotations

from factor_kernel.data.gtja191_factors import (
    GTJA191_EXPECTED_COUNT,
    GTJA191_FACTOR_SET,
    extract_gtja191_factor_definitions,
)


def test_extract_gtja191_factor_definitions_count_and_fields() -> None:
    factors, meta = extract_gtja191_factor_definitions()
    assert len(factors) == GTJA191_EXPECTED_COUNT
    assert meta["factor_set"] == GTJA191_FACTOR_SET
    assert meta["module_name"] == "gtja191Alpha"
    assert meta["num_implemented"] == 191
    assert meta["unimplemented_alpha_indices"] == []
    assert meta["panel_compute"]["supported"] is True
    assert meta["panel_compute"]["coverage"] == "per_factor"
    assert meta["panel_compute"]["engine"] == "factor_kernel_hybrid_evaluator"
    assert meta["panel_compute"]["status_field"] == "execution_status"

    first = factors[0]
    assert first["factor_id"] == "gtja191_001"
    assert first["gtja_name"] == "gtjaAlpha1"
    assert first["expression_lang"] == "dolphindb"
    assert "CORR(RANK(DELTA(LOG(VOLUME)" in first["paper_formula"]
    assert first["parameters"] == ["open", "close", "vol"]
    assert first["implemented"] is True

    # alpha 182 was truncated in an earlier copy of the source (comment and
    # definition merged into one line); restored from upstream 43ace2cc.
    alpha182 = next(item for item in factors if item["index"] == 182)
    assert alpha182["implemented"] is True
    assert alpha182["expression"].startswith(
        "def gtjaAlpha182(open, close, index_open, index_close){"
    )
    assert "mcount(" in alpha182["dolphindb_body"]
    assert "CLOSE<OPEN & BANCHMARKINDEXCLOSE<BANCHMARKINDEXOPEN" in alpha182["paper_formula"]
    assert alpha182["parameters"] == ["open", "close", "index_open", "index_close"]
    assert alpha182["requires_index"] is True


def test_gtja191_transcription_repairs_are_explicit_and_auditable() -> None:
    factors, _ = extract_gtja191_factor_definitions()
    by_index = {int(item["index"]): item for item in factors}

    assert set(index for index, item in by_index.items() if item["normalization_formula"]) == {
        10,
        23,
        54,
        127,
        166,
        180,
        181,
        190,
    }
    assert "STD(ABS(CLOSE - OPEN))" in by_index[54]["paper_formula"]
    assert "TS_STD(ABS(CLOSE-OPEN),10)" in by_index[54]["normalization_formula"]
    assert by_index[54]["normalization_formula_basis"] == "faithful_to_dolphindb_body"
    assert by_index[127]["normalization_formula_basis"] == "paper_intent_corrects_dolphindb_body"
    assert by_index[190]["normalization_formula_basis"] == "paper_intent_corrects_dolphindb_body"
    assert by_index[181]["normalization_formula_basis"] == "faithful_to_dolphindb_body"
    assert by_index[182]["normalization_formula"] is None
    assert by_index[182]["normalization_formula_basis"] is None


def test_gtja191_index_alpha_flags() -> None:
    factors, _ = extract_gtja191_factor_definitions()
    by_index = {int(item["index"]): item for item in factors}
    for index in (30, 75, 149, 181, 182):
        assert by_index[index]["requires_index"] is True


def test_gtja191_182_paper_formula_evaluates_against_a_pandas_oracle() -> None:
    """#182: share of the last 20 days on which the stock and the benchmark moved together.

    Evaluated from the paper formula (the canonical path), not the DolphinDB body:
    upstream counts ``iif(..., 1, 0)`` with ``mcount``, which counts non-null
    cells and is therefore a constant 1.
    """
    import numpy as np
    import pandas as pd

    from factor_kernel.data.formula_normalizer import normalize_factor_formula
    from factor_kernel.factors import FactorRunSpec
    from factor_kernel.factors.expr.evaluator import evaluate_factor_expression

    factors, _ = extract_gtja191_factor_definitions()
    alpha182 = next(item for item in factors if item["index"] == 182)
    canonical = normalize_factor_formula(
        alpha182, factor_set=GTJA191_FACTOR_SET, source_formula=alpha182["paper_formula"]
    )
    assert canonical.status == "normalized"

    dates = pd.bdate_range("2024-01-02", periods=60)
    instruments = [f"S{index:02d}" for index in range(4)]
    rng = np.random.default_rng(182)
    market = pd.MultiIndex.from_product(
        [dates, instruments], names=["datetime", "instrument"]
    ).to_frame(index=False)
    market["$open"] = 10.0 + rng.normal(size=len(market))
    market["$close"] = 10.0 + rng.normal(size=len(market))
    bench_open = pd.DataFrame({"datetime": dates, "value": 3000.0 + rng.normal(size=len(dates))})
    bench_close = pd.DataFrame({"datetime": dates, "value": 3000.0 + rng.normal(size=len(dates))})

    def leaf(expression: str, _: FactorRunSpec) -> pd.DataFrame:
        return market[["datetime", "instrument", expression]].rename(columns={expression: "value"})

    actual = evaluate_factor_expression(
        canonical.expression,
        FactorRunSpec(
            provider_uri="/tmp/qlib-gtja182",
            market="unit",
            start_time=str(dates[0].date()),
            end_time=str(dates[-1].date()),
        ),
        qlib_evaluator=leaf,
        external_fields={"benchmark_open": bench_open, "benchmark_close": bench_close},
    )

    frame = market.merge(bench_open.rename(columns={"value": "bo"}), on="datetime").merge(
        bench_close.rename(columns={"value": "bc"}), on="datetime"
    )
    together = ((frame["$close"] > frame["$open"]) & (frame["bc"] > frame["bo"])) | (
        (frame["$close"] < frame["$open"]) & (frame["bc"] < frame["bo"])
    )
    frame["oracle"] = (
        together.astype(float).groupby(frame["instrument"]).transform(lambda s: s.rolling(20).sum())
        / 20
    )
    joined = actual.merge(
        frame[["datetime", "instrument", "oracle"]], on=["datetime", "instrument"]
    )
    full = joined.dropna(subset=["oracle"])
    assert len(full) == len(instruments) * (len(dates) - 19)
    np.testing.assert_allclose(full["value"].to_numpy(), full["oracle"].to_numpy())
    assert full["value"].nunique() > 1
