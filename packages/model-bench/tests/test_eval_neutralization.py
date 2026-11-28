"""Eval-stage neutralization (internal issue #86, SPEC-0007).

The kernel owns the OLS numerics; these tests pin the stage contract: the whole
stage consumes the residual signal, raw predictions survive only in the audit
artifacts, missing exposures drop rows instead of falling back, and the config
surface is declared structurally and validated semantically.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_kernel.factors import NeutralizationSpec, neutralize_factor_panel
from model_bench.core.config import resolve_config
from model_bench.core.config_contract import compute_contract_digest, validate_contract
from model_bench.core.config_spec import ConfigValidationError, allowed_fields_index
from model_bench.evaluation.config import (
    resolve_eval_defaults,
    validate_eval_config,
    validate_eval_neutralization_config,
)
from model_bench.evaluation.neutralization import (
    _random_basket_active_share,
    apply_eval_neutralization,
    neutralize_prediction_frame,
)
from model_bench.evaluation.pipeline import run_eval_pipeline
from repo_env import config_file

EXPERIMENT_CONFIG = config_file("experiment/daily_alpha158_patchtst_1d.yaml")


def _inputs(n_dates: int = 8, n_instruments: int = 16):
    rng = np.random.default_rng(86)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    instruments = [f"S{index:02d}" for index in range(n_instruments)]
    index = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])
    industry = np.tile(np.array(["bank", "tech", "energy"])[np.arange(n_instruments) % 3], n_dates)
    market_cap = np.exp(rng.uniform(20.0, 24.0, size=len(index)))
    beta = np.where(industry == "bank", 2.0, np.where(industry == "tech", -1.0, 0.0))
    exposure = pd.DataFrame({"industry": industry, "market_cap": market_cap}, index=index)
    exposure = exposure.reset_index()
    rows = []
    for horizon in ("1d", "5d"):
        alpha = rng.normal(size=len(index))
        pred = alpha + beta + 0.3 * np.log(market_cap)
        target = 0.5 * alpha + rng.normal(scale=0.2, size=len(index))
        frame = pd.DataFrame(index=index).reset_index()
        frame["split"] = "test"
        frame["horizon"] = horizon
        frame["pred"] = pred
        frame["target"] = target
        frame["model_name"] = "m"
        frame["run_id"] = "r"
        rows.append(frame)
    prediction = pd.concat(rows, ignore_index=True)
    return prediction, exposure


def _spec(**overrides) -> NeutralizationSpec:
    config = {
        "enabled": True,
        "exposures": [
            {"name": "sw_l1", "column": "industry", "kind": "categorical"},
            {"name": "free_mv", "column": "market_cap", "kind": "continuous", "transform": "log"},
        ],
        "min_observations": 8,
        "min_residual_dof": 3,
        **overrides,
    }
    return NeutralizationSpec.from_config(config)


@pytest.mark.spec("SPEC-0007")
def test_prediction_frame_is_neutralized_per_horizon_and_keeps_raw_in_audit() -> None:
    prediction, exposure = _inputs()

    result = neutralize_prediction_frame(prediction, exposure, spec=_spec(), active_share_top_k=5)

    assert list(result.frame.columns) == list(prediction.columns)
    assert len(result.frame) == len(prediction)
    assert result.summary["dropped_rows"] == 0
    for horizon in ("1d", "5d"):
        rows = prediction[prediction["horizon"] == horizon]
        expected = neutralize_factor_panel(
            rows[["datetime", "instrument"]].assign(factor_value=rows["pred"].to_numpy()),
            exposure,
            spec=_spec(),
        ).panel
        actual = result.frame[result.frame["horizon"] == horizon].sort_values(
            ["datetime", "instrument"]
        )
        np.testing.assert_allclose(
            actual["pred"].to_numpy(), expected["factor_value"].to_numpy(), atol=1.0e-10
        )
        summary = result.summary["horizons"][horizon]
        assert summary["successful_groups"] == 8
        assert summary["raw_exposure_r2_mean"] > 0.3
        assert summary["residual_exposure_r2_mean"] < 1.0e-12
        assert summary["rankic_retention_ratio"] is not None
        # Neutralizing a signal that is mostly industry beta moves the top-k basket
        # towards the universe mix: the random-basket yardstick is reported alongside.
        assert summary["sw_l1_active_share_neutralized"] < summary["sw_l1_active_share_raw"]
        assert summary["sw_l1_active_share_random_baseline"] > 0.0
    audit = result.audit_frame
    assert {"pred_raw", "pred", "neutralization_status"} <= set(audit.columns)
    assert audit["neutralization_status"].eq("ok").all()
    assert not np.allclose(audit["pred_raw"], audit["pred"])


@pytest.mark.spec("SPEC-0007")
def test_missing_exposure_rows_are_dropped_not_passed_through_raw() -> None:
    prediction, exposure = _inputs()
    exposure = exposure[
        ~(
            (exposure["instrument"] == "S03")
            & (exposure["datetime"] == exposure["datetime"].iloc[0])
        )
    ]

    result = neutralize_prediction_frame(prediction, exposure, spec=_spec())

    assert result.summary["dropped_rows"] == 2  # one instrument-day, two horizons
    dropped = result.audit_frame[result.audit_frame["neutralization_status"] != "ok"]
    assert set(dropped["instrument"]) == {"S03"}
    assert dropped["pred"].isna().all() and dropped["pred_raw"].notna().all()
    assert result.summary["horizons"]["1d"]["dropped_by_status"] == {"missing_exposure": 1}
    assert not (
        (result.frame["instrument"] == "S03")
        & (result.frame["datetime"] == exposure["datetime"].min())
    ).any()


def test_disabled_stage_returns_frames_untouched() -> None:
    prediction, _ = _inputs()
    frames = {"test": prediction}

    out, results, identity = apply_eval_neutralization(
        frames, {"neutralization": {"enabled": False}}
    )

    assert out is frames and results == {} and identity is None


def _stage_context(tmp_path, exposure_path, *, extra_eval: dict | None = None):
    prediction, _ = _inputs()
    prediction_path = tmp_path / "test_predictions.parquet"
    prediction.to_parquet(prediction_path, index=False)
    paths = SimpleNamespace(
        predictions_dir=tmp_path,
        metrics_dir=tmp_path / "metrics",
        figures_dir=tmp_path / "figures",
        manifests_dir=tmp_path / "manifests",
    )
    for path in (paths.metrics_dir, paths.figures_dir, paths.manifests_dir):
        path.mkdir()
    eval_cfg = {
        "enabled": True,
        "prediction_splits": ["test"],
        "prediction_paths": {"test": str(prediction_path)},
        "metrics": {"error": [], "factor": ["rankic_mean"], "backtest": []},
        "backtest": {"enabled": False},
        "plots": {"enabled": False},
        "neutralization": {
            "enabled": True,
            "exposure_panel_path": str(exposure_path),
            "exposures": [
                {"name": "sw_l1", "column": "industry", "kind": "categorical"},
                {
                    "name": "free_mv",
                    "column": "market_cap",
                    "kind": "continuous",
                    "transform": "log",
                },
            ],
            "min_observations": 8,
            "min_residual_dof": 3,
        },
        **(extra_eval or {}),
    }
    return SimpleNamespace(
        config={"eval": eval_cfg},
        paths=paths,
        logger=logging.getLogger(__name__),
        run_id="neutralization-test",
    ), prediction


@pytest.mark.spec("SPEC-0007")
def test_eval_pipeline_consumes_residual_and_writes_audit_artifacts(tmp_path) -> None:
    _, exposure = _inputs()
    exposure_path = tmp_path / "exposure.parquet"
    exposure.to_parquet(exposure_path, index=False)
    ctx, prediction = _stage_context(tmp_path, exposure_path)

    summary = run_eval_pipeline(ctx)

    metrics_dir = ctx.paths.metrics_dir
    for name in (
        "neutralization_metrics.json",
        "test_neutralized_predictions.parquet",
        "test_neutralization_daily.parquet",
        "test_neutralization_coefficients.parquet",
        "test_neutralization_ic_daily.parquet",
    ):
        assert (metrics_dir / name).exists(), name
    payload = json.loads((metrics_dir / "neutralization_metrics.json").read_text())
    assert payload["enabled"] and payload["exposure_panel_path"] == str(exposure_path)
    assert set(payload["splits"]["test"]["horizons"]) == {"1d", "5d"}
    assert summary["neutralization"]["splits"]["test"]["output_rows"] == len(prediction)
    # The stage's own RankIC is the neutralized one, i.e. what the audit reports as
    # neutralized_rankic_mean, not the raw signal's.
    horizon_summary = payload["splits"]["test"]["horizons"]["1d"]
    assert summary["factor_metrics"]["test"]["rankic_mean/1d"] == pytest.approx(
        horizon_summary["neutralized_rankic_mean"], abs=1.0e-9
    )
    assert summary["factor_metrics"]["test"]["rankic_mean/1d"] != pytest.approx(
        horizon_summary["raw_rankic_mean"], abs=1.0e-6
    )
    eval_metrics = json.loads((metrics_dir / "eval_metrics.json").read_text())
    assert "neutralization" in eval_metrics


def test_eval_pipeline_without_neutralization_does_not_emit_its_artifacts(tmp_path) -> None:
    _, exposure = _inputs()
    exposure_path = tmp_path / "exposure.parquet"
    exposure.to_parquet(exposure_path, index=False)
    ctx, _ = _stage_context(tmp_path, exposure_path)
    ctx.config["eval"]["neutralization"] = {"enabled": False}

    summary = run_eval_pipeline(ctx)

    assert "neutralization" not in summary
    assert not (ctx.paths.metrics_dir / "neutralization_metrics.json").exists()
    assert "neutralization" not in json.loads(
        (ctx.paths.metrics_dir / "eval_metrics.json").read_text()
    )


def test_semantic_validation_requires_exposures_and_existing_panel(tmp_path) -> None:
    base = {
        "enabled": True,
        "exposures": [{"name": "sw_l1", "column": "industry", "kind": "categorical"}],
        "exposure_panel_path": str(tmp_path / "missing.parquet"),
    }
    with pytest.raises(ValueError, match="does not exist"):
        validate_eval_neutralization_config(base)
    with pytest.raises(ValueError, match="at least one entry"):
        validate_eval_neutralization_config({**base, "exposures": []})
    with pytest.raises(ValueError, match="exposure_panel_path"):
        validate_eval_neutralization_config({**base, "exposure_panel_path": None})
    with pytest.raises(ValueError, match="parquet or CSV"):
        validate_eval_neutralization_config({**base, "exposure_panel_path": str(tmp_path / "x.h5")})
    with pytest.raises(ValueError, match="Invalid eval.neutralization"):
        validate_eval_neutralization_config({**base, "min_observations": 1})
    assert validate_eval_neutralization_config({"enabled": False}) is None

    exposure_path = tmp_path / "exposure.csv"
    exposure_path.write_text("datetime,instrument,industry\n2024-01-02,S00,bank\n")
    spec = validate_eval_neutralization_config({**base, "exposure_panel_path": str(exposure_path)})
    assert spec is not None and spec.exposures[0].name == "sw_l1"

    # It is wired into the stage-level validator and the defaults resolver.
    resolved = resolve_eval_defaults({"eval": {"enabled": True, "metrics": ["rankic"]}})
    assert resolved["eval"]["neutralization"] == {"enabled": False}
    resolved["eval"]["neutralization"] = {**base}
    with pytest.raises(ValueError, match="does not exist"):
        validate_eval_config(resolved)


def test_structural_spec_declares_eval_neutralization() -> None:
    index = allowed_fields_index()
    assert "neutralization" in index["eval"]
    assert "exposure_panel_path" in index["eval.neutralization"]
    assert "kind" in index["eval.neutralization.exposures"]
    with pytest.raises(ConfigValidationError, match=r"eval\.neutralization\.min_observatons"):
        resolve_config(EXPERIMENT_CONFIG, overrides=["eval.neutralization.min_observatons=30"])
    resolved = resolve_config(
        EXPERIMENT_CONFIG,
        overrides=[
            "eval.neutralization.enabled=true",
            "eval.neutralization.exposure_panel_path=/tmp/x.parquet",
            "eval.neutralization.exposures=[{name: sw_l1, column: industry, kind: categorical}]",
        ],
    )
    assert resolved["eval"]["neutralization"]["exposures"][0]["kind"] == "categorical"


@pytest.mark.spec("SPEC-0001")
def test_contract_digest_tracks_neutralization_semantics_but_not_the_panel_path() -> None:
    base = {
        "eval": {
            "horizons": [1],
            "neutralization": {
                "enabled": True,
                "exposure_panel_path": "/a/panel.parquet",
                "exposures": [{"name": "sw_l1", "column": "industry", "kind": "categorical"}],
            },
        }
    }
    disabled = {"eval": {**base["eval"], "neutralization": {"enabled": False}}}
    other_taxonomy = {
        "eval": {
            **base["eval"],
            "neutralization": {
                **base["eval"]["neutralization"],
                "exposures": [{"name": "sw_l2", "column": "industry", "kind": "categorical"}],
            },
        }
    }
    moved_panel = {
        "eval": {
            **base["eval"],
            "neutralization": {
                **base["eval"]["neutralization"],
                "exposure_panel_path": "/b.parquet",
            },
        }
    }
    assert compute_contract_digest(base) != compute_contract_digest(disabled)
    assert compute_contract_digest(base) != compute_contract_digest(other_taxonomy)
    assert compute_contract_digest(base) == compute_contract_digest(moved_panel)
    # Opt-in section: absent and ``enabled: false`` digest identically, so every
    # config written before the stage existed keeps its contract digest.
    assert compute_contract_digest({"eval": {"horizons": [1]}}) == compute_contract_digest(disabled)


# ---------------------------------------------------------------------------
# Exposure content identity (review on internal #341): the path is a location, the digest
# of the slice actually read is the semantic input.
# ---------------------------------------------------------------------------


def _neutralization_cfg(path, **overrides) -> dict:
    return {
        "neutralization": {
            "enabled": True,
            "exposure_panel_path": str(path),
            "exposures": [
                {"name": "sw_l1", "column": "industry", "kind": "categorical"},
                {
                    "name": "free_mv",
                    "column": "market_cap",
                    "kind": "continuous",
                    "transform": "log",
                },
            ],
            "min_observations": 8,
            "min_residual_dof": 3,
            **overrides,
        }
    }


def _digest_for(tmp_path, prediction, exposure, name="exposure.parquet", **overrides) -> str:
    path = tmp_path / name
    exposure.to_parquet(path, index=False)
    _, _, identity = apply_eval_neutralization(
        {"test": prediction}, _neutralization_cfg(path, **overrides)
    )
    return identity.digest


@pytest.mark.spec("SPEC-0007")
def test_same_path_changed_content_inside_slice_changes_the_digest(tmp_path) -> None:
    prediction, exposure = _inputs()
    before = _digest_for(tmp_path, prediction, exposure)

    edited = exposure.copy()
    edited.loc[
        (edited["instrument"] == "S04") & (edited["datetime"] == edited["datetime"].max()),
        "industry",
    ] = "bank"  # S04 is tech in _inputs()
    after = _digest_for(tmp_path, prediction, edited)  # same file name, new content

    assert before != after
    recapped = exposure.copy()
    recapped.loc[recapped.index[3], "market_cap"] *= 1.0 + 1.0e-9
    assert _digest_for(tmp_path, prediction, recapped) not in {before, after}


@pytest.mark.spec("SPEC-0007")
def test_rows_outside_the_predicted_slice_do_not_change_the_digest(tmp_path) -> None:
    prediction, exposure = _inputs()
    before = _digest_for(tmp_path, prediction, exposure)

    later = exposure[exposure["datetime"] == exposure["datetime"].max()].copy()
    later["datetime"] = later["datetime"] + pd.Timedelta(days=30)
    unpredicted = pd.DataFrame(
        {
            "datetime": exposure["datetime"].unique(),
            "instrument": "S99",
            "industry": "bank",
            "market_cap": 1.0e9,
        }
    )
    grown = pd.concat([exposure, later, unpredicted], ignore_index=True)
    grown = grown.assign(industry_name="extra column the spec never reads")

    assert _digest_for(tmp_path, prediction, grown, name="grown.parquet") == before


def test_pinned_digest_mismatch_fails_closed_and_match_passes(tmp_path) -> None:
    prediction, exposure = _inputs()
    observed = _digest_for(tmp_path, prediction, exposure)
    path = tmp_path / "exposure.parquet"

    _, _, identity = apply_eval_neutralization(
        {"test": prediction}, _neutralization_cfg(path, exposure_digest=observed)
    )
    assert identity.pinned == observed and identity.to_dict()["exposure_digest_pinned"]

    stale = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match=f"observed {observed}"):
        apply_eval_neutralization(
            {"test": prediction}, _neutralization_cfg(path, exposure_digest=stale)
        )
    with pytest.raises(ValueError, match="sha256:<64 hex>"):
        validate_eval_neutralization_config(
            _neutralization_cfg(path, exposure_digest="md5:abc")["neutralization"]
        )


@pytest.mark.spec("SPEC-0007")
def test_eval_pipeline_records_the_exposure_digest(tmp_path) -> None:
    _, exposure = _inputs()
    exposure_path = tmp_path / "exposure.parquet"
    exposure.to_parquet(exposure_path, index=False)
    ctx, prediction = _stage_context(tmp_path, exposure_path)

    summary = run_eval_pipeline(ctx)

    _, _, identity = apply_eval_neutralization({"test": prediction}, ctx.config["eval"])
    payload = json.loads((ctx.paths.metrics_dir / "neutralization_metrics.json").read_text())
    assert payload["exposure_digest"] == identity.digest
    assert payload["exposure_digest_rows"] == len(exposure)
    assert payload["exposure_digest_pinned"] is False
    assert summary["neutralization"]["exposure_digest"] == identity.digest


@pytest.mark.spec("SPEC-0001")
def test_exposure_digest_is_semantic_and_required_under_enforced_contracts() -> None:
    def config(**neutralization):
        return {
            "contract": {"name": "c", "enforce": True},
            "eval": {
                "neutralization": {
                    "enabled": True,
                    "exposure_panel_path": "/same/path.parquet",
                    "exposures": [{"name": "sw_l1", "column": "industry", "kind": "categorical"}],
                    **neutralization,
                }
            },
        }

    first = config(exposure_digest="sha256:" + "a" * 64)
    second = config(exposure_digest="sha256:" + "b" * 64)
    assert compute_contract_digest(first) != compute_contract_digest(second)

    validate_contract(first)
    with pytest.raises(ValueError, match="exposure_digest is required"):
        validate_contract(config())
    validate_contract({**config(), "contract": {"name": "c", "enforce": False}})


# ---------------------------------------------------------------------------
# Random-basket yardstick: exact, without replacement.
# ---------------------------------------------------------------------------


def test_random_basket_matches_exact_enumeration_without_replacement() -> None:
    from itertools import combinations

    industries = ["A", "A", "A", "B", "B", "C"]
    universe = pd.DataFrame(
        {"datetime": pd.Timestamp("2024-01-02"), "industry": industries, "x": range(6)}
    )
    weights = pd.Series(industries).value_counts(normalize=True)
    exact = []
    for basket in combinations(range(6), 2):
        picked = pd.Series([industries[i] for i in basket]).value_counts(normalize=True)
        exact.append(0.5 * picked.reindex(weights.index, fill_value=0.0).sub(weights).abs().sum())
    expected = float(np.mean(exact))

    result = _random_basket_active_share(universe, column="industry", top_k=2, n_draws=40_000)

    assert result["mean"] == pytest.approx(expected, abs=3.0e-3)
    assert result["p05"] <= result["mean"] <= result["p95"]
    full = _random_basket_active_share(universe, column="industry", top_k=10)
    assert full["mean"] == 0.0


def test_random_basket_is_deterministic_and_reports_the_tail_share() -> None:
    prediction, exposure = _inputs()
    first = neutralize_prediction_frame(prediction, exposure, spec=_spec(), active_share_top_k=5)
    second = neutralize_prediction_frame(prediction, exposure, spec=_spec(), active_share_top_k=5)
    one, two = first.summary["horizons"]["1d"], second.summary["horizons"]["1d"]
    assert one["sw_l1_active_share_random_baseline"] == two["sw_l1_active_share_random_baseline"]
    share = one["sw_l1_active_share_neutralized_below_random_share"]
    assert share is not None and 0.0 <= share <= 1.0
