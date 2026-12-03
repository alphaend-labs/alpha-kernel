"""Tests for declarative ablation planning and materialization."""

import json
import shutil
from pathlib import Path

import pytest

from model_bench.core.ablation import AblationDimension, AblationManifest, AblationPlan
from model_bench.core.config_contract import LISTING_AGE_BASIS, AblationValidationError

ROOT = Path(__file__).parents[1]
PROFILE = ROOT / "configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml"


def test_one_factor_plan_materializes_baseline_and_variants(tmp_path: Path) -> None:
    plan = AblationPlan(
        name="lookback",
        base_config=PROFILE,
        dimensions=(
            AblationDimension(
                name="lookback",
                values=(
                    {"dataset.lookback": 20},
                    {"dataset.lookback": 60},
                ),
            ),
        ),
    )

    manifest = plan.materialize(tmp_path / "plan")

    assert manifest.mode == "one_factor_at_a_time"
    assert len(manifest.runs) == 3
    assert manifest.varied_paths == ("dataset.lookback",)
    assert len({run.common_contract_digest for run in manifest.runs}) == 1
    assert (tmp_path / "plan" / "manifest.json").exists()
    assert all(
        run.resolved_config_path is not None
        and (tmp_path / "plan" / run.resolved_config_path).exists()
        for run in manifest.runs
    )

    for run in manifest.runs:
        outputs = run.resolved_config["outputs"]
        assert Path(outputs["dataset_path"]).parent == (
            tmp_path / "plan" / "runs" / run.run_id / "outputs"
        )
        assert Path(outputs["feature_panel_path"]).parent == (
            tmp_path / "plan" / "runs" / run.run_id / "outputs"
        )
        assert run.resolved_config["runtime"]["config_digest"] == run.config_digest


def test_filter_ablation_inherits_the_declared_listing_age_basis(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    defaults = ROOT / "configs/defaults/filters/tradable_strict.yaml"
    base.write_text(
        f'extends: ["{defaults}"]\n'
        "trading_filter: {drop_new_listing: false}\n"
        "reference: {enabled: true}\n"
    )
    plan = AblationPlan(
        name="listing_age",
        base_config=base,
        dimensions=(
            AblationDimension(name="filter", values=({"trading_filter.drop_new_listing": True},)),
        ),
    )
    output = tmp_path / "plan"
    plan.materialize(output)
    disabled, enabled = AblationManifest.from_json(output / "manifest.json").runs
    for run in (disabled, enabled):
        assert run.resolved_config["trading_filter"]["listing_age_basis"] == LISTING_AGE_BASIS
    assert disabled.contract_digest != enabled.contract_digest
    assert disabled.common_contract_digest == enabled.common_contract_digest


def test_cartesian_plan_combines_independent_dimensions() -> None:
    plan = AblationPlan(
        name="lookback_lr",
        base_config=PROFILE,
        mode="cartesian",
        dimensions=(
            AblationDimension(
                name="lookback",
                values=(
                    {"dataset.lookback": 20},
                    {"dataset.lookback": 60},
                ),
            ),
            AblationDimension(
                name="learning_rate",
                values=(
                    {"train.lr": 1.0e-4},
                    {"train.lr": 2.0e-4},
                ),
            ),
        ),
    )

    manifest = plan.materialize()

    assert len(manifest.runs) == 5
    assert manifest.varied_paths == ("dataset.lookback", "train.lr")
    assert len({run.run_id for run in manifest.runs}) == 5


def test_dimension_can_couple_multiple_paths() -> None:
    dimension = AblationDimension(
        name="window_representation",
        values=(
            {"dataset.lookback": 20, "train.batch_size": 128},
            {"dataset.lookback": 60, "train.batch_size": 512},
        ),
    )

    assert dimension.paths == ("dataset.lookback", "train.batch_size")

    plan = AblationPlan(
        name="window_representation",
        base_config=PROFILE,
        dimensions=(dimension,),
    )
    manifest = plan.materialize()

    assert len(manifest.runs) == 3
    assert manifest.varied_paths == dimension.paths


def test_plan_digest_and_run_ids_are_deterministic() -> None:
    kwargs = {
        "name": "lookback",
        "base_config": PROFILE,
        "dimensions": (
            AblationDimension(
                name="lookback",
                values=({"dataset.lookback": 20}, {"dataset.lookback": 60}),
            ),
        ),
    }
    first = AblationPlan(**kwargs).materialize()
    second = AblationPlan(**kwargs).materialize()

    assert first.plan_digest == second.plan_digest
    assert [run.run_id for run in first.runs] == [run.run_id for run in second.runs]
    assert [run.contract_digest for run in first.runs] == [
        run.contract_digest for run in second.runs
    ]
    assert [run.config_digest for run in first.runs] == [run.config_digest for run in second.runs]


def test_dimension_paths_must_be_disjoint() -> None:
    with pytest.raises(ValueError, match="only one ablation dimension"):
        AblationPlan(
            name="overlap",
            base_config=PROFILE,
            dimensions=(
                AblationDimension(
                    name="first",
                    values=({"dataset.lookback": 20},),
                ),
                AblationDimension(
                    name="second",
                    values=({"dataset.lookback": 60},),
                ),
            ),
        )


def test_metadata_paths_cannot_be_ablation_dimensions() -> None:
    with pytest.raises(ValueError, match="ignored metadata"):
        AblationPlan(
            name="device",
            base_config=PROFILE,
            dimensions=(
                AblationDimension(
                    name="device",
                    values=({"runtime.device": "cpu"},),
                ),
            ),
        )


def test_plan_identity_survives_config_tree_copy(tmp_path: Path) -> None:
    copied_configs = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", copied_configs)
    copied_profile = copied_configs / "profiles/daily_alpha158_csi500_2018_2024_h123.yaml"
    dimension = AblationDimension(
        name="lookback",
        values=({"dataset.lookback": 20}, {"dataset.lookback": 60}),
    )

    first = AblationPlan(
        name="lookback",
        base_config=PROFILE,
        dimensions=(dimension,),
    ).materialize(tmp_path / "first")
    second = AblationPlan(
        name="lookback",
        base_config=copied_profile,
        dimensions=(dimension,),
    ).materialize(tmp_path / "second")

    assert first.plan_digest == second.plan_digest
    assert [run.run_id for run in first.runs] == [run.run_id for run in second.runs]
    assert [run.contract_digest for run in first.runs] == [
        run.contract_digest for run in second.runs
    ]
    assert [run.config_digest for run in first.runs] != [run.config_digest for run in second.runs]


def test_missing_dimension_path_is_rejected() -> None:
    plan = AblationPlan(
        name="typo",
        base_config=PROFILE,
        dimensions=(
            AblationDimension(
                name="lookback",
                values=({"dataset.lookbak": 20}, {"dataset.lookbak": 60}),
            ),
        ),
    )

    with pytest.raises(AblationValidationError, match="missing from the resolved base"):
        plan.materialize()


def test_baseline_equal_dimension_value_is_folded_into_baseline() -> None:
    plan = AblationPlan(
        name="lookback",
        base_config=PROFILE,
        dimensions=(
            AblationDimension(
                name="lookback",
                values=({"dataset.lookback": 40}, {"dataset.lookback": 60}),
            ),
        ),
    )

    manifest = plan.materialize()

    assert len(manifest.runs) == 2
    assert manifest.runs[0].label == "baseline"
    assert manifest.runs[0].assignments == {}
    assert manifest.runs[1].assignments == {"dataset.lookback": 60}


def test_plan_file_loader_resolves_relative_base_config(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    plan_dir = tmp_path / "plans"
    plan_dir.mkdir()
    plan_path = plan_dir / "lookback.yaml"
    plan_path.write_text(
        """
schema_version: "1"
name: lookback
base_config: ../configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml
dimensions:
  - name: lookback
    values:
      - dataset.lookback: 20
      - dataset.lookback: 60
""".strip()
        + "\n",
        encoding="utf-8",
    )

    plan = AblationPlan.from_file(plan_path)

    assert (
        plan.base_config
        == (tmp_path / "configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml").resolve()
    )
    manifest = plan.materialize(tmp_path / "materialized")
    assert len(manifest.runs) == 3
    assert (tmp_path / "materialized" / "manifest.json").exists()


def test_plan_file_schema_rejects_unknown_and_missing_fields() -> None:
    plan = AblationPlan(
        name="lookback",
        base_config=PROFILE,
        dimensions=(
            AblationDimension(
                name="lookback",
                values=({"dataset.lookback": 20}, {"dataset.lookback": 60}),
            ),
        ),
    )
    payload = plan.to_dict()

    with pytest.raises(ValueError, match="Unknown ablation plan field"):
        AblationPlan.from_dict({**payload, "fixed_override": []})
    with pytest.raises(ValueError, match="missing required field"):
        AblationPlan.from_dict({key: value for key, value in payload.items() if key != "name"})
    with pytest.raises(ValueError, match="Unknown ablation dimension field"):
        AblationPlan.from_dict(
            {
                **payload,
                "dimensions": [{**payload["dimensions"][0], "path": []}],
            }
        )


def test_materialize_rejects_different_plan_in_existing_output(tmp_path: Path) -> None:
    output_dir = tmp_path / "materialized"
    first = AblationPlan(
        name="lookback",
        base_config=PROFILE,
        dimensions=(
            AblationDimension(
                name="lookback",
                values=({"dataset.lookback": 20}, {"dataset.lookback": 60}),
            ),
        ),
    )
    second = AblationPlan(
        name="lookback",
        base_config=PROFILE,
        dimensions=(
            AblationDimension(
                name="lookback",
                values=({"dataset.lookback": 20}, {"dataset.lookback": 80}),
            ),
        ),
    )

    first.materialize(output_dir)
    (output_dir / "execution.json").write_text(
        json.dumps({"plan_digest": first.plan_digest}),
        encoding="utf-8",
    )

    with pytest.raises(AblationValidationError, match="different plan_digest"):
        second.materialize(output_dir)

    replaced = second.materialize(output_dir, force=True)
    assert replaced.plan_digest == second.plan_digest
    assert not (output_dir / "execution.json").exists()
    assert (output_dir / f"execution.{first.plan_digest[:8]}.json").exists()


@pytest.mark.parametrize("inherited", [False, True])
def test_reference_ablation_projects_resolved_payload_without_partial_config(inherited):
    from copy import deepcopy

    from model_bench.core.ablation import _common_contract_digest

    config = {"eval": {"backtest": {"reference": {"path": "/first.csv", "sha256": "a" * 64}}}}
    if inherited:
        config["reference"] = {"path": "/fallback.csv", "sha256": "b" * 64}
    moved = deepcopy(config)
    moved["eval"]["backtest"]["reference"]["path"] = "/moved.csv"
    path_dimension = ["eval.backtest.reference.path"]
    assert _common_contract_digest(config, path_dimension) == _common_contract_digest(
        moved, path_dimension
    )
    changed = deepcopy(moved)
    changed["eval"]["backtest"]["reference"]["sha256"] = "c" * 64
    assert _common_contract_digest(config, path_dimension) != _common_contract_digest(
        changed, path_dimension
    )
    content_dimension = [*path_dimension, "eval.backtest.reference.sha256"]
    assert _common_contract_digest(config, content_dimension) == _common_contract_digest(
        changed, content_dimension
    )
    # Projection never weakens complete-config validation.
    malformed = deepcopy(config)
    malformed.pop("reference", None)
    malformed["eval"]["backtest"]["reference"].pop("path")
    with pytest.raises(ValueError, match="sha256 requires path"):
        _common_contract_digest(malformed, content_dimension)


@pytest.mark.parametrize("source_path", ["reference.dataset_store", "clickhouse.database"])
def test_reference_ablation_projects_consumed_global_alias(source_path):
    from copy import deepcopy

    from model_bench.core.ablation import _common_contract_digest

    config = {"reference": {"dataset_store": "/first"}, "eval": {"backtest": {"reference": {}}}}
    if source_path.startswith("clickhouse"):
        config.pop("reference")
        config["clickhouse"] = {"host": "source", "database": "first"}
    changed = deepcopy(config)
    if source_path.startswith("clickhouse"):
        changed["clickhouse"]["database"] = "second"
    else:
        changed["reference"]["dataset_store"] = "/second"
    assert _common_contract_digest(config, [source_path]) == _common_contract_digest(
        changed, [source_path]
    )


def test_reference_path_dimension_materializes_and_round_trips(tmp_path):
    import yaml

    from model_bench.core.ablation import AblationManifest
    from model_bench.core.config import resolve_config

    config = resolve_config(PROFILE)
    config["contract"]["enforce"] = False
    config["eval"]["backtest"]["reference"] = {"path": "/original.csv", "sha256": "a" * 64}
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(config))
    plan = AblationPlan(
        name="reference-location",
        base_config=base,
        dimensions=(
            AblationDimension(
                name="location", values=({"eval.backtest.reference.path": "/moved.csv"},)
            ),
        ),
    )
    result = plan.materialize(tmp_path / "planned")
    assert len(result.runs) == 2
    assert len({r.common_contract_digest for r in result.runs}) == 1
    assert len({r.contract_digest for r in result.runs}) == 1
    assert len(AblationManifest.from_json(tmp_path / "planned/manifest.json").runs) == 2


@pytest.mark.parametrize("raw_path", ["reference.clickhouse", "clickhouse"])
def test_reference_common_contract_preserves_local_overlays_when_parent_varies(raw_path):
    from copy import deepcopy

    from model_bench.core.ablation import _common_contract_digest

    config = {
        "reference": {"clickhouse": {"host": "global", "database": "fixed"}},
        "eval": {"backtest": {"reference": {"clickhouse": {"database": "local"}}}},
    }
    if raw_path == "clickhouse":
        config["clickhouse"] = config.pop("reference")["clickhouse"]
    changed = deepcopy(config)
    target = (
        changed["clickhouse"] if raw_path == "clickhouse" else changed["reference"]["clickhouse"]
    )
    target["host"] = "other"
    assert _common_contract_digest(config, [raw_path]) == _common_contract_digest(
        changed, [raw_path]
    )
    changed["eval"]["backtest"]["reference"]["clickhouse"]["database"] = "other-local"
    assert _common_contract_digest(config, [raw_path]) != _common_contract_digest(
        changed, [raw_path]
    )


def test_reference_common_contract_tracks_top_fallback_after_clearing_nested_connection():
    from copy import deepcopy

    from model_bench.core.ablation import _common_contract_digest

    config = {
        "reference": {"clickhouse": {"host": "unused", "database": "unused"}},
        "clickhouse": {"host": "first", "database": "fixed"},
        "eval": {"backtest": {"reference": {"clickhouse": None}}},
    }
    changed = deepcopy(config)
    changed["clickhouse"]["host"] = "second"
    assert _common_contract_digest(config, ["clickhouse.host"]) == _common_contract_digest(
        changed, ["clickhouse.host"]
    )
    changed["clickhouse"]["database"] = "undeclared-change"
    assert _common_contract_digest(config, ["clickhouse.host"]) != _common_contract_digest(
        changed, ["clickhouse.host"]
    )


def test_reference_projection_preserves_other_optional_stage_dimension_semantics():
    from copy import deepcopy

    from model_bench.core.ablation import _common_contract_digest

    config = {
        "eval": {
            "backtest": {"reference": {"path": "/source.csv", "sha256": "a" * 64}},
            "neutralization": {"enabled": False, "exposure_digest": "sha256:" + "b" * 64},
        }
    }
    enabled = deepcopy(config)
    enabled["eval"]["neutralization"]["enabled"] = True
    dimension = ["eval.neutralization.enabled"]
    assert _common_contract_digest(config, dimension) == _common_contract_digest(enabled, dimension)


@pytest.mark.parametrize("dimension", ["reference.clickhouse", "clickhouse"])
def test_partial_global_connection_section_dimension_materializes(tmp_path, dimension):
    import yaml

    base = tmp_path / "partial-connection.yaml"
    base.write_text(
        yaml.safe_dump(
            {
                "contract": {"name": "synthetic-partial", "enforce": False},
                "clickhouse": {"host": "top-host", "database": "top-db"},
                "reference": {"clickhouse": {"host": "global-host"}},
                "eval": {"backtest": {"reference": {}}},
            }
        )
    )
    first = (
        {"host": "global-host"}
        if dimension.startswith("reference")
        else {"host": "top-host", "database": "top-db"}
    )
    second = {**first, "database": "other-db"}
    plan = AblationPlan(
        name="partial-source",
        base_config=base,
        dimensions=(
            AblationDimension(name="source", values=({dimension: first}, {dimension: second})),
        ),
    )
    result = plan.materialize(tmp_path / "planned")
    assert len(result.runs) == 2  # the first assignment duplicates the baseline
    assert len({r.common_contract_digest for r in result.runs}) == 1


def test_global_alias_projection_cannot_hide_top_source_when_local_clears_global():
    from copy import deepcopy

    from model_bench.core.ablation import _common_contract_digest

    config = {
        "reference": {"clickhouse": {"host": "unused"}},
        "clickhouse": {"host": "fixed", "database": "fixed-db"},
        "eval": {"backtest": {"reference": {"clickhouse": None}}},
    }
    changed = deepcopy(config)
    changed["clickhouse"]["database"] = "undeclared-top-change"
    dimension = ["reference.clickhouse.host"]
    assert _common_contract_digest(config, dimension) != _common_contract_digest(changed, dimension)
