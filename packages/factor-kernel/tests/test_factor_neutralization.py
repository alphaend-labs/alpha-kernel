from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors import (
    NeutralizationExposure,
    NeutralizationSpec,
    evaluate_neutralization,
    evaluate_neutralization_matrix,
    exposure_panel_digest,
    neutralize_factor_matrix,
    neutralize_factor_panel,
)


def _spec(**overrides) -> NeutralizationSpec:
    values = {
        "exposures": (
            NeutralizationExposure("industry", "industry", "categorical"),
            NeutralizationExposure("size", "market_cap", "continuous", "log"),
        ),
        "min_observations": 6,
        "min_residual_dof": 2,
    }
    values.update(overrides)
    return NeutralizationSpec(**values)


def _panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    instruments = [f"S{index}" for index in range(8)]
    dates = pd.to_datetime(["2024-01-02"] * 8 + ["2024-01-03"] * 8)
    repeated = instruments * 2
    industry = ["A"] * 4 + ["B"] * 4 + ["A"] * 4 + ["B"] * 4
    market_cap = np.exp(np.tile(np.linspace(1.0, 2.4, 8), 2))
    alpha = np.tile(np.array([1.0, -1.0, -0.5, 0.5, 0.8, -0.8, -0.3, 0.3]), 2)
    industry_beta = np.array([2.0 if value == "B" else -1.0 for value in industry])
    score = alpha + industry_beta + 3.0 * np.log(market_cap)
    factor = pd.DataFrame(
        {
            "datetime": dates,
            "instrument": repeated,
            "factor_id": "combined",
            "factor_name": "Combined",
            "factor_value": score,
        }
    )
    exposure = pd.DataFrame(
        {
            "datetime": dates,
            "instrument": repeated,
            "industry": industry,
            "market_cap": market_cap,
        }
    )
    return factor, exposure


@pytest.mark.spec("SPEC-0007")
def test_neutralization_removes_daily_industry_and_log_size_exposure() -> None:
    factor, exposure = _panels()

    result = neutralize_factor_panel(factor, exposure, spec=_spec())

    assert result.panel["factor_value"].notna().all()
    assert result.panel["raw_factor_value"].equals(factor["factor_value"])
    assert result.daily_diagnostics["status"].eq("ok").all()
    assert result.daily_diagnostics["residual_exposure_r2"].max() < 1.0e-20
    assert result.daily_diagnostics["max_abs_orthogonality_moment"].max() < 1.0e-14
    assert result.summary["successful_groups"] == 2
    assert set(result.coefficients["exposure"]) == {"intercept", "industry_B", "size"}


def test_neutralization_is_invariant_to_input_row_order() -> None:
    factor, exposure = _panels()
    expected = neutralize_factor_panel(factor, exposure, spec=_spec()).panel

    actual = neutralize_factor_panel(
        factor.sample(frac=1.0, random_state=3),
        exposure.sample(frac=1.0, random_state=7),
        spec=_spec(),
    ).panel

    np.testing.assert_allclose(actual["factor_value"], expected["factor_value"], atol=1.0e-12)


@pytest.mark.spec("SPEC-0007")
def test_missing_exposure_never_falls_back_to_raw_signal() -> None:
    factor, exposure = _panels()
    exposure.loc[0, "market_cap"] = np.nan

    result = neutralize_factor_panel(factor, exposure, spec=_spec(min_observations=5))

    missing = result.panel.loc[
        (result.panel["datetime"] == pd.Timestamp("2024-01-02"))
        & (result.panel["instrument"] == "S0")
    ].iloc[0]
    assert pd.isna(missing["factor_value"])
    assert missing["neutralization_status"] == "missing_exposure"
    assert pd.notna(missing["raw_factor_value"])


def test_missing_exposure_raise_policy_is_explicit() -> None:
    factor, exposure = _panels()
    exposure.loc[0, "industry"] = None

    with pytest.raises(ValueError, match="missing or invalid exposures"):
        neutralize_factor_panel(
            factor,
            exposure,
            spec=_spec(missing_exposure_policy="raise"),
        )


def test_non_positive_log_exposure_is_invalid() -> None:
    factor, exposure = _panels()
    exposure.loc[0, "market_cap"] = 0.0

    result = neutralize_factor_panel(factor, exposure, spec=_spec(min_observations=5))

    row = result.panel.loc[result.panel["instrument"] == "S0"].iloc[0]
    assert pd.isna(row["factor_value"])
    assert row["neutralization_status"] == "missing_exposure"


def test_neutralized_output_cannot_be_neutralized_twice_silently() -> None:
    factor, exposure = _panels()
    result = neutralize_factor_panel(factor, exposure, spec=_spec())

    with pytest.raises(ValueError, match="already contains neutralization output"):
        neutralize_factor_panel(result.panel, exposure, spec=_spec())


def test_insufficient_group_can_be_marked_nan_but_not_raw() -> None:
    factor, exposure = _panels()

    result = neutralize_factor_panel(
        factor,
        exposure,
        spec=_spec(min_observations=20, insufficient_policy="nan"),
    )

    assert result.panel["factor_value"].isna().all()
    assert result.panel["neutralization_status"].eq("insufficient_group").all()
    assert result.daily_diagnostics["status"].eq("insufficient").all()
    assert result.summary["insufficient_groups"] == 2


def test_insufficient_group_preserves_missing_reason_per_row() -> None:
    factor, exposure = _panels()
    exposure.loc[0, "market_cap"] = np.nan
    factor.loc[1, "factor_value"] = np.nan

    result = neutralize_factor_panel(
        factor,
        exposure,
        spec=_spec(min_observations=20, insufficient_policy="nan"),
    )

    first_date = result.panel[result.panel["datetime"] == pd.Timestamp("2024-01-02")]
    statuses = first_date.set_index("instrument")["neutralization_status"]
    assert statuses["S0"] == "missing_exposure"
    assert statuses["S1"] == "missing_factor"
    assert statuses.drop(["S0", "S1"]).eq("insufficient_group").all()


@pytest.mark.spec("SPEC-0007")
def test_evaluation_uses_same_finite_sample_and_reports_mean_ratio() -> None:
    factor, exposure = _panels()
    result = neutralize_factor_panel(factor, exposure, spec=_spec())
    labels = result.panel[["datetime", "instrument"]].copy()
    labels["label_1d"] = result.panel["factor_value"] + np.tile(np.linspace(-0.1, 0.1, 8), 2)

    evaluation = evaluate_neutralization(result, labels, min_observations=6)

    assert set(evaluation.daily.columns) >= {
        "datetime",
        "factor_id",
        "raw_ic",
        "neutralized_ic",
        "raw_rankic",
        "neutralized_rankic",
    }
    summary = evaluation.summary
    assert summary["factor_id"] == "combined"
    assert summary["dates"] == 2
    assert summary["ic_retention_ratio"] == pytest.approx(
        summary["neutralized_ic_mean"] / summary["raw_ic_mean"]
    )


def test_spec_rejects_invalid_categorical_log_transform() -> None:
    with pytest.raises(ValueError, match="Categorical"):
        NeutralizationExposure("industry", "industry", "categorical", "log")


# ---------------------------------------------------------------------------
# Wide-form matrix API: one design per date, many factor columns at once.
# ---------------------------------------------------------------------------


def _matrix_inputs(n_dates: int = 6, n_instruments: int = 12, n_factors: int = 5):
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    instruments = [f"S{index:02d}" for index in range(n_instruments)]
    index = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])
    industry = np.tile(np.array(["A", "B", "C"])[np.arange(n_instruments) % 3], n_dates)
    market_cap = np.exp(rng.uniform(1.0, 3.0, size=len(index)))
    beta = np.where(industry == "A", -1.0, np.where(industry == "B", 0.5, 2.0))
    exposure = pd.DataFrame(
        {"industry": industry, "market_cap": market_cap}, index=index
    ).reset_index()
    wide = pd.DataFrame(index=index).reset_index()
    for factor_index in range(n_factors):
        alpha = rng.normal(size=len(index))
        wide[f"f{factor_index}"] = alpha + (factor_index + 1) * beta + 0.7 * np.log(market_cap)
    return wide, exposure


def _long_panel(wide: pd.DataFrame, column: str) -> pd.DataFrame:
    return wide[["datetime", "instrument", column]].rename(columns={column: "factor_value"})


@pytest.mark.spec("SPEC-0007")
def test_matrix_residuals_match_panel_residuals_column_by_column() -> None:
    wide, exposure = _matrix_inputs()
    spec = _spec(min_observations=8, min_residual_dof=3)

    matrix = neutralize_factor_matrix(wide, exposure, spec=spec)

    assert matrix.summary["successful_groups"] == 6
    assert matrix.summary["dropped_cells"] == 0
    assert matrix.daily_diagnostics["max_abs_orthogonality_moment"].max() < 1.0e-12
    for column in matrix.factor_columns:
        panel = neutralize_factor_panel(_long_panel(wide, column), exposure, spec=spec).panel
        np.testing.assert_allclose(
            matrix.values[column].to_numpy(), panel["factor_value"].to_numpy(), atol=1.0e-10
        )
    pd.testing.assert_frame_equal(
        matrix.raw_values[["datetime", "instrument"]], matrix.values[["datetime", "instrument"]]
    )


@pytest.mark.spec("SPEC-0007")
def test_matrix_handles_distinct_nan_patterns_like_the_panel_api() -> None:
    wide, exposure = _matrix_inputs()
    spec = _spec(min_observations=8, min_residual_dof=3)
    # Two columns with different missing rows share the date; one is complete.
    wide.loc[wide.index[[0, 5]], "f1"] = np.nan
    wide.loc[wide.index[[3]], "f2"] = np.nan
    exposure.loc[exposure.index[7], "market_cap"] = np.nan  # missing exposure on day 1

    matrix = neutralize_factor_matrix(wide, exposure, spec=spec)

    assert matrix.row_status.iloc[7] == "missing_exposure"
    assert matrix.values.iloc[7, 2:].isna().all()
    assert matrix.raw_values.iloc[7, 2:].notna().all()
    assert np.isnan(matrix.values.loc[0, "f1"]) and np.isnan(matrix.values.loc[3, "f2"])
    for column in matrix.factor_columns:
        panel = neutralize_factor_panel(_long_panel(wide, column), exposure, spec=spec).panel
        np.testing.assert_allclose(
            matrix.values[column].to_numpy(), panel["factor_value"].to_numpy(), atol=1.0e-10
        )
    assert matrix.summary["dropped_cells"] == 5  # 5 factor cells lost to the missing exposure


def test_matrix_insufficient_column_is_nan_or_raises_never_raw() -> None:
    wide, exposure = _matrix_inputs(n_instruments=9)
    first_day = wide["datetime"] == wide["datetime"].iloc[0]
    wide.loc[first_day & (wide["instrument"] > "S03"), "f0"] = np.nan  # 4 finite rows left

    lenient = neutralize_factor_matrix(
        wide,
        exposure,
        spec=_spec(min_observations=6, min_residual_dof=2, insufficient_policy="nan"),
    )
    day = lenient.daily_diagnostics.iloc[0]
    assert day["status"] == "ok"
    assert day["insufficient_columns"] == 1 and day["neutralized_columns"] == 4
    assert lenient.values.loc[first_day, "f0"].isna().all()
    assert lenient.values.loc[first_day, "f1"].notna().all()
    assert lenient.summary["insufficient_column_dates"] == 1

    with pytest.raises(ValueError, match=r"insufficient for factor columns \['f0'\]"):
        neutralize_factor_matrix(wide, exposure, spec=_spec(min_observations=6, min_residual_dof=2))


def test_matrix_insufficient_date_marks_every_row() -> None:
    wide, exposure = _matrix_inputs(n_instruments=9)

    result = neutralize_factor_matrix(
        wide, exposure, spec=_spec(min_observations=20, insufficient_policy="nan")
    )

    assert result.row_status.eq("insufficient_group").all()
    assert result.values[result.factor_columns].isna().all().all()
    assert result.summary["insufficient_groups"] == result.summary["groups"]


def test_matrix_rejects_non_numeric_and_duplicate_inputs() -> None:
    wide, exposure = _matrix_inputs()
    with pytest.raises(ValueError, match="must be numeric"):
        neutralize_factor_matrix(wide.assign(name="x"), exposure, spec=_spec())
    with pytest.raises(ValueError, match="duplicate market keys"):
        neutralize_factor_matrix(pd.concat([wide, wide.iloc[:1]]), exposure, spec=_spec())
    with pytest.raises(ValueError, match="duplicate exposure columns"):
        neutralize_factor_matrix(wide.assign(industry=1.0), exposure, spec=_spec())


@pytest.mark.spec("SPEC-0007")
def test_matrix_evaluation_matches_panel_evaluation_per_factor() -> None:
    wide, exposure = _matrix_inputs()
    spec = _spec(min_observations=8, min_residual_dof=3)
    wide.loc[wide.index[[0, 5]], "f1"] = np.nan
    matrix = neutralize_factor_matrix(wide, exposure, spec=spec)
    rng = np.random.default_rng(7)
    labels = wide[["datetime", "instrument"]].copy()
    labels["label_1d"] = matrix.values["f0"].fillna(0.0) + rng.normal(scale=0.5, size=len(wide))

    evaluation = evaluate_neutralization_matrix(matrix, labels, min_observations=6)

    assert evaluation.summary["factor_count"] == 5
    assert set(evaluation.daily["factor_id"]) == set(matrix.factor_columns)
    for column in matrix.factor_columns:
        panel = neutralize_factor_panel(_long_panel(wide, column), exposure, spec=spec)
        expected = evaluate_neutralization(panel, labels, min_observations=6).summary
        actual = evaluation.summary["by_factor"][column]
        for key in (
            "raw_ic_mean",
            "neutralized_ic_mean",
            "raw_rankic_mean",
            "rankic_retention_ratio",
        ):
            assert actual[key] == pytest.approx(expected[key], abs=1.0e-12), (column, key)


# ---------------------------------------------------------------------------
# Exposure content identity and t statistics.
# ---------------------------------------------------------------------------


@pytest.mark.spec("SPEC-0007")
def test_exposure_digest_is_content_identity_not_layout() -> None:
    _, exposure = _matrix_inputs()
    columns = ["industry", "market_cap"]
    base = exposure_panel_digest(exposure, columns=columns)

    shuffled = exposure.sample(frac=1.0, random_state=1).reset_index(drop=True)
    assert exposure_panel_digest(shuffled, columns=columns) == base
    assert exposure_panel_digest(exposure.assign(extra=1.0), columns=columns) == base
    assert exposure_panel_digest(exposure, columns=list(reversed(columns))) != base
    assert base.startswith("sha256:") and len(base) == len("sha256:") + 64

    one_industry = exposure.copy()
    one_industry.loc[5, "industry"] = "Z"
    assert exposure_panel_digest(one_industry, columns=columns) != base
    nudged_cap = exposure.copy()
    nudged_cap.loc[5, "market_cap"] = np.nextafter(nudged_cap.loc[5, "market_cap"], np.inf)
    assert exposure_panel_digest(nudged_cap, columns=columns) != base
    assert exposure_panel_digest(exposure.drop(index=5), columns=columns) != base


def test_exposure_digest_canonicalises_nulls_and_signed_zero() -> None:
    _, exposure = _matrix_inputs()
    columns = ["industry", "market_cap"]
    left = exposure.copy()
    right = exposure.copy()
    left.loc[0, "market_cap"] = np.nan
    right.loc[0, "market_cap"] = float("nan")
    left.loc[1, "market_cap"] = 0.0
    right.loc[1, "market_cap"] = -0.0
    left.loc[2, "industry"] = None
    right["industry"] = right["industry"].astype("string")
    right.loc[2, "industry"] = pd.NA
    assert exposure_panel_digest(left, columns=columns) == exposure_panel_digest(
        right, columns=columns
    )
    with pytest.raises(ValueError, match="duplicate market keys"):
        exposure_panel_digest(pd.concat([exposure, exposure.iloc[:1]]), columns=columns)


@pytest.mark.spec("SPEC-0007")
def test_summary_reports_plain_t_of_daily_series() -> None:
    wide, exposure = _matrix_inputs(n_dates=12)
    spec = _spec(min_observations=8, min_residual_dof=3)
    matrix = neutralize_factor_matrix(wide, exposure, spec=spec)
    rng = np.random.default_rng(11)
    labels = wide[["datetime", "instrument"]].copy()
    labels["label_1d"] = matrix.values["f0"] + rng.normal(scale=2.0, size=len(wide))

    evaluation = evaluate_neutralization_matrix(matrix, labels, min_observations=6)

    daily = evaluation.daily[evaluation.daily["factor_id"] == "f0"]
    summary = evaluation.summary["by_factor"]["f0"]
    for column in ("raw_ic", "neutralized_ic", "raw_rankic", "neutralized_rankic"):
        values = daily[column].to_numpy()
        expected = values.mean() / (values.std(ddof=1) / np.sqrt(len(values)))
        assert summary[f"{column}_t"] == pytest.approx(expected, rel=1.0e-12)
